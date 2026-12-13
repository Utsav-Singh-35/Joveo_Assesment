"""Thin Adzuna client: paging, retries with backoff, and defensive parsing of messy results."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import httpx

from . import config
from .analysis import COUNTRY_CURRENCY
from .schemas import Posting

log = logging.getLogger(__name__)
BASE_URL = "https://api.adzuna.com/v1/api/jobs"


class JobsAPIError(Exception):
    """Raised when the jobs API cannot be used. `fatal` means retrying will not help."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _get(url: str, params: dict) -> dict:
    """GET with retries on timeouts, 429 and 5xx. Error text never includes the API key."""
    last = "unknown error"
    for attempt in range(config.HTTP_RETRIES + 1):
        wait = config.HTTP_BACKOFF * (2**attempt)
        try:
            r = httpx.get(url, params=params, timeout=config.HTTP_TIMEOUT)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last = f"network error ({type(e).__name__})"
        else:
            if r.status_code in (401, 403):
                raise JobsAPIError(
                    "Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)",
                    fatal=True,
                )
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                retry_after = r.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    wait = max(wait, float(retry_after))
            elif r.status_code >= 400:
                raise JobsAPIError(f"HTTP {r.status_code} from Adzuna")
            else:
                try:
                    return r.json()
                except ValueError:
                    raise JobsAPIError("Adzuna returned invalid JSON") from None
        if attempt < config.HTTP_RETRIES:
            log.warning("Adzuna call failed (%s); retrying in %.1fs", last, wait)
            _sleep(wait)
    raise JobsAPIError(f"gave up after {config.HTTP_RETRIES + 1} attempts: {last}")


def _cache_path(url: str, params: dict) -> Path:
    """Cache key ignores credentials, so keys never end up on disk or in file names."""
    safe = {k: v for k, v in sorted(params.items()) if k not in ("app_id", "app_key")}
    digest = hashlib.sha256(json.dumps([url, safe]).encode()).hexdigest()[:24]
    return Path(config.CACHE_DIR) / f"{digest}.json"


def _cached_get(url: str, params: dict) -> dict:
    """_get with an on-disk cache. Saves API quota on repeated runs (24h by default)."""
    if not config.ADZUNA_CACHE:
        return _get(url, params)
    path = _cache_path(url, params)
    try:
        if path.exists() and time.time() - path.stat().st_mtime < config.CACHE_TTL_HOURS * 3600:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass  # unreadable cache entry: just refetch
    data = _get(url, params)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass  # cache is best-effort
    return data


def _parse_posting(raw: dict, currency: str) -> Posting | None:
    """Parse one result; return None for rows too broken to use."""
    try:
        if not raw.get("id") or not raw.get("title"):
            return None
        created = None
        if raw.get("created"):
            try:
                created = datetime.fromisoformat(str(raw["created"]).replace("Z", "+00:00"))
            except ValueError:
                created = None
        return Posting(
            id=str(raw["id"]),
            title=str(raw["title"]).strip(),
            company=((raw.get("company") or {}).get("display_name") or None),
            location=((raw.get("location") or {}).get("display_name") or None),
            description=(raw.get("description") or "")[: config.DESCRIPTION_CHARS],
            created=created,
            url=raw.get("redirect_url"),
            salary_min=_num(raw.get("salary_min")),
            salary_max=_num(raw.get("salary_max")),
            salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
            currency=currency,
        )
    except Exception:  # one malformed row must not sink the whole page
        return None


def _num(v) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def search_postings(
    *,
    title: str,
    location: str,
    country: str,
    max_days_old: int = 30,
    pages: int = 1,
    distance_km: int | None = None,
) -> dict:
    """Fetch up to `pages` pages (50 each). Never raises: returns what it got plus an error.

    Returns {"postings": [Posting dicts], "total_available": int|None, "error": str|None,
    "fatal": bool, "skipped_rows": int}.
    """
    country = (country or "").lower()
    if country not in COUNTRY_CURRENCY:
        return {
            "postings": [], "total_available": None, "fatal": False, "skipped_rows": 0,
            "error": f"unsupported country '{country}'. Supported: {sorted(COUNTRY_CURRENCY)}",
        }  # fmt: skip
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        return {
            "postings": [], "total_available": None, "fatal": True, "skipped_rows": 0,
            "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set",
        }  # fmt: skip

    currency = COUNTRY_CURRENCY[country]
    postings: list[dict] = []
    skipped = 0
    total = None
    error = None
    fatal = False
    for page in range(1, max(1, min(pages, 8)) + 1):
        params = {
            "app_id": config.ADZUNA_APP_ID,
            "app_key": config.ADZUNA_APP_KEY,
            "title_only": title,  # match the title only, not every mention in the description
            "results_per_page": config.RESULTS_PER_PAGE,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        if location:
            params["where"] = location
        if distance_km:
            params["distance"] = distance_km
        try:
            data = _cached_get(f"{BASE_URL}/{country}/search/{page}", params)
        except JobsAPIError as e:
            error, fatal = str(e), e.fatal
            break
        total = data.get("count", total)
        results = data.get("results") or []
        for raw in results:
            p = _parse_posting(raw, currency)
            if p:
                postings.append(p.model_dump(mode="json"))
            else:
                skipped += 1
        if len(results) < config.RESULTS_PER_PAGE:
            break
    return {
        "postings": postings, "total_available": total, "error": error,
        "fatal": fatal, "skipped_rows": skipped,
    }  # fmt: skip
