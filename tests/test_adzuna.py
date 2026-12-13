import httpx
import pytest

from talent_scout import adzuna, config


class Resp:
    def __init__(self, status, payload=None, headers=None):
        self.status_code, self._p, self.headers = status, payload, headers or {}

    def json(self):
        if self._p is None:
            raise ValueError("not json")
        return self._p


def script(monkeypatch, responses):
    it = iter(responses)
    calls = []

    def fake_get(url, params, timeout):
        calls.append(url)
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(adzuna.httpx, "get", fake_get)
    return calls


def test_retries_rate_limit_then_succeeds(monkeypatch):
    calls = script(monkeypatch, [Resp(429, headers={"Retry-After": "1"}), httpx.ReadTimeout("t"), Resp(200, {"results": []})])
    assert adzuna._get("http://x", {}) == {"results": []}
    assert len(calls) == 3


def test_gives_up_after_retries(monkeypatch):
    script(monkeypatch, [Resp(503)] * (config.HTTP_RETRIES + 1))
    with pytest.raises(adzuna.JobsAPIError) as e:
        adzuna._get("http://x", {})
    assert "HTTP 503" in str(e.value) and not e.value.fatal


def test_auth_failure_is_fatal_and_not_retried(monkeypatch):
    calls = script(monkeypatch, [Resp(403)])
    with pytest.raises(adzuna.JobsAPIError) as e:
        adzuna._get("http://x", {})
    assert e.value.fatal and len(calls) == 1


def test_error_text_never_contains_the_key(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "SECRETKEY")
    script(monkeypatch, [httpx.ConnectError("https://x?app_key=SECRETKEY")] * (config.HTTP_RETRIES + 1))
    out = adzuna.search_postings(title="a", location="b", country="in")
    assert out["error"] and "SECRETKEY" not in out["error"]


def test_partial_results_survive_a_later_page_failure(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "k")
    rows = [{"id": str(i), "title": "Data Analyst"} for i in range(50)]
    script(monkeypatch, [Resp(200, {"count": 500, "results": rows})] + [Resp(500)] * (config.HTTP_RETRIES + 1))
    out = adzuna.search_postings(title="Data Analyst", location="x", country="in", pages=2)
    assert len(out["postings"]) == 50 and out["error"]


def test_unsupported_country_and_missing_keys(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "")
    assert "unsupported" in adzuna.search_postings(title="a", location="b", country="zz")["error"]
    assert adzuna.search_postings(title="a", location="b", country="in")["fatal"]


def test_cache_serves_repeat_requests_without_calling_the_api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADZUNA_CACHE", True)
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(adzuna, "_get", lambda url, params: calls.append(1) or {"count": 1, "results": []})
    a = adzuna._cached_get("http://x", {"app_id": "i", "app_key": "SECRET", "what": "a"})
    b = adzuna._cached_get("http://x", {"app_id": "i", "app_key": "SECRET", "what": "a"})
    assert a == b and len(calls) == 1
    assert "SECRET" not in "".join(f.read_text() + f.name for f in tmp_path.iterdir())
