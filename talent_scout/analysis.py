"""Deterministic analysis: dedupe, relevance, salary normalisation, skills, stats, facts.

Everything numeric in the final brief is computed here, not by the LLM. The LLM only extracts
per-posting skills and phrases findings, so every number traces back to real postings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from difflib import SequenceMatcher
from datetime import datetime, timezone

from . import config
from .schemas import (
    BatchExtraction,
    EmployerCount,
    Fact,
    MarketStats,
    Posting,
    Recency,
    SalaryStats,
    SkillCount,
)

# Adzuna country code -> (currency symbol/code used in text, ISO code)
COUNTRY_CURRENCY = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}  # fmt: skip
SUPPORTED_COUNTRIES = sorted(COUNTRY_CURRENCY)

HOURS_PER_YEAR = 2080
# A mid-point below this (in the posting's currency) is treated as an hourly rate, not annual pay.
HOURLY_CUTOFF = {"INR": 5_000, "MXN": 3_000, "BRL": 1_000, "ZAR": 2_000, "PLN": 1_000}
HOURLY_CUTOFF_DEFAULT = 500
# Annual values above this are treated as data errors.
MAX_PLAUSIBLE_ANNUAL = 20_000_000


# --------------------------------------------------------------------------- dedupe
def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe(postings: list[Posting], existing: list[Posting] | None = None) -> list[Posting]:
    """Return the postings not already seen, by id or by (title, company, location).

    Job boards repost the same ad under new ids, hence the second key.
    """
    seen_ids, seen_keys = set(), set()
    for p in existing or []:
        seen_ids.add(p.id)
        seen_keys.add((_norm(p.title), _norm(p.company), _norm(p.location)))
    fresh: list[Posting] = []
    for p in postings:
        key = (_norm(p.title), _norm(p.company), _norm(p.location))
        if p.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        fresh.append(p)
    return fresh


# --------------------------------------------------------------------------- relevance
_STOP = {"a", "an", "the", "of", "and", "or", "for", "in", "to", "at", "with", "-", "/"}


def _tokens(text: str) -> set[str]:
    return {t for t in _norm(text).split() if t not in _STOP}


def relevance_score(title: str, variants: list[str]) -> float:
    """Best fraction of any variant's tokens that appear in the posting title (0..1)."""
    title_tokens = _tokens(title)
    best = 0.0
    for v in variants:
        vt = _tokens(v)
        if vt:
            best = max(best, len(vt & title_tokens) / len(vt))
    return best


def filter_relevant(
    postings: list[Posting], variants: list[str], threshold: float = 0.6
) -> list[Posting]:
    return [p for p in postings if relevance_score(p.title, variants) >= threshold]


# --------------------------------------------------------------------------- salary
def annual_salary(p: Posting) -> tuple[float | None, str]:
    """Normalise a posting's pay to one annual figure.

    Returns (value, status) where status is 'ok', 'none', 'predicted' or 'implausible'.
    Adzuna-predicted salaries are excluded: they are estimates, not employer disclosures.
    """
    lo, hi = p.salary_min, p.salary_max
    if lo is None and hi is None:
        return None, "none"
    if p.salary_is_predicted:
        return None, "predicted"
    vals = [v for v in (lo, hi) if v is not None and v > 0]
    if not vals:
        return None, "none"
    mid = sum(vals) / len(vals)
    cutoff = HOURLY_CUTOFF.get(p.currency, HOURLY_CUTOFF_DEFAULT)
    if mid < cutoff:  # looks hourly
        mid *= HOURS_PER_YEAR
    if mid < cutoff * 10 or mid > MAX_PLAUSIBLE_ANNUAL:
        return None, "implausible"
    return mid, "ok"


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], q[1], q[2]


def salary_stats(postings: list[Posting], currency: str) -> SalaryStats | None:
    values, predicted, implausible = [], 0, 0
    for p in postings:
        v, status = annual_salary(p)
        if status == "ok":
            values.append(v)
        elif status == "predicted":
            predicted += 1
        elif status == "implausible":
            implausible += 1
    if not values:
        return None
    p25, med, p75 = _quartiles(sorted(values))
    return SalaryStats(
        currency=currency,
        n_disclosed=len(values),
        share_disclosed=len(values) / len(postings),
        n_excluded_predicted=predicted,
        n_excluded_implausible=implausible,
        median=med,
        p25=p25,
        p75=p75,
        minimum=min(values),
        maximum=max(values),
    )


# --------------------------------------------------------------------------- skills
# Spelling variants merged into one canonical name. Keys are compared after _skill_key().
_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre": "PostgreSQL",
    "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server",
    "microsoftsqlserver": "SQL Server", "tsql": "SQL Server",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "js": "JavaScript", "javascript": "JavaScript", "es6": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js",
    "reactjs": "React", "react": "React", "reactnative": "React Native",
    "vue": "Vue.js", "vuejs": "Vue.js", "angularjs": "Angular", "angular": "Angular",
    "py": "Python", "python3": "Python", "python": "Python",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "pbi": "Power BI",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "aws": "AWS", "amazonwebservices": "AWS", "azure": "Azure", "microsoftazure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "ai": "AI", "artificialintelligence": "AI", "nlp": "NLP",
    "cicd": "CI/CD", "ci": "CI/CD", "jenkins": "Jenkins",
    "golang": "Go", "go": "Go", "csharp": "C#", "cpp": "C++", "dotnet": ".NET", "net": ".NET",
    "sql": "SQL", "tableau": "Tableau", "looker": "Looker", "dbt": "dbt",
    "pyspark": "Spark", "apachespark": "Spark", "spark": "Spark",
    "gsheets": "Google Sheets", "googlesheets": "Google Sheets",
    "stakeholdermanagement": "Stakeholder Management",
    "communicationskills": "Communication", "communication": "Communication",
    "amazonredshift": "Redshift", "awsredshift": "Redshift", "apachekafka": "Kafka",
    "googlebigquery": "BigQuery", "bigquery": "BigQuery", "apacheairflow": "Airflow",
    "microsoftfabric": "Microsoft Fabric", "msfabric": "Microsoft Fabric",
    "scikitlearn": "scikit-learn", "sklearn": "scikit-learn",
    "github": "GitHub", "gitlab": "GitLab", "git": "Git",
    "restapi": "REST APIs", "restapis": "REST APIs", "restful": "REST APIs", "rest": "REST APIs",
    "html5": "HTML", "html": "HTML", "css3": "CSS", "css": "CSS",
    "sas": "SAS", "r": "R", "rlanguage": "R", "rprogramming": "R",
}  # fmt: skip


def _skill_key(skill: str) -> str:
    return re.sub(r"[^a-z0-9]", "", skill.lower().replace("c++", "cpp").replace("c#", "csharp"))


def canonical_skill(skill: str) -> str | None:
    skill = re.sub(r"\([^)]*\)", " ", skill)  # "SQL (MySQL)" -> "SQL"
    skill = re.sub(r"\s+(programming|language|framework)$", "", skill.strip(), flags=re.I)
    skill = " ".join(skill.split()).strip(".,;:")
    if not skill or len(skill) > 40:
        return None
    key = _skill_key(skill)
    if not key:
        return None
    if key in _ALIASES:
        return _ALIASES[key]
    # Keep the writer's casing if it already has capitals (e.g. "Salesforce"), else title-case.
    return skill if any(c.isupper() for c in skill) else skill.title()


def posting_skill_set(skills: list[str]) -> set[str]:
    """Canonical skills for ONE posting; a set, so each skill counts once per posting."""
    out = {canonical_skill(s) for s in skills[:25]}
    return {s for s in out if s}


# --------------------------------------------------------------------------- employers
_COMPANY_SUFFIX = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "llp", "ltd", "limited",
    "pvt", "private", "plc", "gmbh", "ag", "sa", "lp", "the",
}  # fmt: skip


def employer_key(name: str) -> str:
    """Normalise a company name so "Oracle" and "Oracle Corporation, Inc." count as one."""
    words = [w for w in _norm(name).split() if w not in _COMPANY_SUFFIX]
    return " ".join(words) or _norm(name)


def employer_counts(postings: list[Posting]) -> tuple[Counter, dict[str, str]]:
    """Count postings per employer. Returns (counts by key, display name by key).

    The display name is the shortest raw spelling seen for that employer.
    """
    counts: Counter[str] = Counter()
    display: dict[str, str] = {}
    for p in postings:
        if not (p.company and p.company.strip()):
            continue
        raw = p.company.strip()
        key = employer_key(raw)
        counts[key] += 1
        if key not in display or len(raw) < len(display[key]):
            display[key] = raw
    return counts, display


# --------------------------------------------------------------------------- aggregate
def merge_extractions(batch_results: list[dict]) -> tuple[dict[str, set[str]], set[str], list[str]]:
    """Merge batch results -> (skills by posting id, ids flagged irrelevant, error messages)."""
    skills: dict[str, set[str]] = {}
    irrelevant: set[str] = set()
    errors: list[str] = []
    for br in batch_results:
        if br.get("error"):
            errors.append(f"batch {br.get('batch_index')}: {br['error']}")
        for ex in br.get("extractions", []):
            if not ex["relevant"]:
                irrelevant.add(ex["id"])
            else:
                skills[ex["id"]] = posting_skill_set(ex["skills"])
    return skills, irrelevant, errors


def merge_similar_skills(skills_by_id: dict[str, set[str]], cutoff: float = 0.9) -> dict[str, set[str]]:
    """Merge near-identical spellings across the whole result set (e.g. "Kubernets" -> "Kubernetes").

    The most frequent spelling in a group wins. Names that differ in digits are never merged
    ("Python 2" vs "Python 3"), and short names are left alone to avoid false merges (Java/Javas).
    """
    freq: Counter[str] = Counter(s for skills in skills_by_id.values() for s in skills)
    reps: list[str] = []
    mapping: dict[str, str] = {}
    for name, _ in freq.most_common():
        key = _skill_key(name)
        target = name
        if len(key) >= 6:
            for rep in reps:
                rkey = _skill_key(rep)
                digits_match = re.sub(r"\D", "", key) == re.sub(r"\D", "", rkey)
                if len(rkey) >= 6 and digits_match and SequenceMatcher(None, key, rkey).ratio() >= cutoff:
                    target = rep
                    break
        if target == name:
            reps.append(name)
        mapping[name] = target
    return {pid: {mapping[s] for s in skills} for pid, skills in skills_by_id.items()}


def compute_stats(
    *,
    n_fetched: int,
    n_after_dedupe: int,
    postings: list[Posting],
    skills_by_id: dict[str, set[str]],
    window_days: int,
    currency: str,
    now: datetime | None = None,
) -> MarketStats:
    """Compute every number in the brief from the (already relevance-filtered) postings."""
    now = now or datetime.now(timezone.utc)

    ages = []
    for p in postings:
        if p.created:
            created = p.created if p.created.tzinfo else p.created.replace(tzinfo=timezone.utc)
            ages.append(max((now - created).total_seconds() / 86400, 0))
    recency = Recency()
    if ages:
        recency = Recency(
            median_age_days=round(statistics.median(ages), 1),
            newest_age_days=round(min(ages), 1),
            pct_last_14_days=round(100 * sum(a <= 14 for a in ages) / len(ages), 1),
        )

    employers, display = employer_counts(postings)
    top_employers = [EmployerCount(name=display[k], postings=c) for k, c in employers.most_common(8)]

    skills_by_id = merge_similar_skills(skills_by_id)
    analysed = [p for p in postings if p.id in skills_by_id]
    counts: Counter[str] = Counter()
    for p in analysed:
        counts.update(skills_by_id[p.id])
    skills = [
        SkillCount(skill=s, postings=c, share=round(c / len(analysed), 3))
        for s, c in counts.most_common(15)
    ]

    return MarketStats(
        n_fetched=n_fetched,
        n_after_dedupe=n_after_dedupe,
        n_relevant=len(postings),
        n_analysed=len(analysed),
        window_days=window_days,
        currency=currency,
        recency=recency,
        top_employers=top_employers,
        n_with_employer=sum(employers.values()),
        salary=salary_stats(postings, currency),
        skills=skills,
    )


# --------------------------------------------------------------------------- confidence
def confidence_for(n: int, *, disclosure_share: float | None = None, spread: float | None = None):
    """Map the number of postings behind a claim to High / Medium / Low.

    n >= 30 -> High, n >= 10 -> Medium, else Low. Salary claims are further limited:
    pay disclosed by under 25% of postings drops one level (disclosers are not a random sample),
    and a wide spread (p75/p25 > 2) caps the claim at Medium.
    """
    level = 2 if n >= config.CONF_HIGH_MIN else 1 if n >= config.CONF_MEDIUM_MIN else 0
    if disclosure_share is not None and disclosure_share < config.SALARY_MIN_DISCLOSURE:
        level = max(0, level - 1)
    if spread is not None and spread > config.SALARY_MAX_SPREAD:
        level = min(level, 1)
    return ["Low", "Medium", "High"][level]


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def build_facts(stats: MarketStats) -> list[Fact]:
    """Turn stats into citable facts with their evidence count and confidence."""
    facts: list[Fact] = []
    n = stats.n_relevant

    rec = stats.recency
    recency_txt = ""
    if rec.median_age_days is not None:
        recency_txt = (
            f" {rec.pct_last_14_days:.0f}% were posted in the last 14 days "
            f"(median age {rec.median_age_days:.0f} days)."
        )
    facts.append(
        Fact(
            id="demand",
            dimension="demand",
            text=f"{n} relevant postings in the last {stats.window_days} days.{recency_txt}",
            n=n,
            confidence=confidence_for(n),
        )
    )

    if n == 0:
        return facts

    if stats.top_employers:
        top = stats.top_employers[:5]
        listed = ", ".join(f"{e.name} ({e.postings})" for e in top)
        facts.append(
            Fact(
                id="employers",
                dimension="demand",
                text=f"Top employers by number of postings: {listed}.",
                n=stats.n_with_employer,
                confidence=confidence_for(stats.n_with_employer),
            )
        )

    sal = stats.salary
    if sal:
        spread = sal.p75 / sal.p25 if sal.p25 else None
        facts.append(
            Fact(
                id="salary",
                dimension="compensation",
                text=(
                    f"Median annual salary {_money(sal.median, sal.currency)}; middle 50% of "
                    f"postings pay {_money(sal.p25, sal.currency)} to "
                    f"{_money(sal.p75, sal.currency)} (based on {sal.n_disclosed} postings)."
                ),
                n=sal.n_disclosed,
                confidence=confidence_for(
                    sal.n_disclosed, disclosure_share=sal.share_disclosed, spread=spread
                ),
            )
        )
        facts.append(
            Fact(
                id="disclosure",
                dimension="compensation",
                text=(
                    f"{sal.share_disclosed * 100:.0f}% of relevant postings disclose pay "
                    f"({sal.n_disclosed} of {n})."
                ),
                n=n,
                confidence=confidence_for(n),
            )
        )
    else:
        facts.append(
            Fact(
                id="disclosure",
                dimension="compensation",
                text=f"None of the {n} relevant postings disclose usable pay.",
                n=n,
                confidence=confidence_for(n),
            )
        )

    for i, s in enumerate(stats.skills[:8]):
        facts.append(
            Fact(
                id=f"skill_{i + 1}",
                dimension="skills",
                text=(
                    f"{s.skill} is requested in {s.share * 100:.0f}% of analysed postings "
                    f"({s.postings} of {stats.n_analysed})."
                ),
                n=s.postings,
                confidence=confidence_for(s.postings),
            )
        )
    return facts


# --------------------------------------------------------------------------- grounding check
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[float]:
    out = set()
    for m in _NUM.findall(text):
        try:
            out.add(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def numbers_grounded(text: str, allowed_text: str) -> bool:
    """True if every number in `text` also appears in `allowed_text` (small integers excepted)."""
    allowed = _numbers(allowed_text)
    return all(x in allowed or (x == int(x) and x <= 10) for x in _numbers(text))


def batches(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def validate_extraction(extraction: BatchExtraction, expected_ids: list[str]):
    """Keep only extractions for ids we sent (the model may invent or drop ids)."""
    expected = set(expected_ids)
    seen, kept = set(), []
    for ex in extraction.postings:
        if ex.id in expected and ex.id not in seen:
            seen.add(ex.id)
            kept.append(ex)
    missing = [i for i in expected_ids if i not in seen]
    return kept, missing
