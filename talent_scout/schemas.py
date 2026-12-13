"""Pydantic models: LLM output schemas, domain objects and the final brief.

The LangGraph state itself stores plain dicts (model_dump()) because checkpointed Pydantic
objects are being blocked by newer LangGraph serializers. Models here validate at node
boundaries.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# --------------------------------------------------------------------------- request
class HiringRequest(BaseModel):
    role: str | None = Field(None, description="Job title / role, e.g. 'Data Analyst'")
    location: str | None = Field(None, description="City, state or country as the user gave it")
    country_code: str | None = Field(
        None, description="Two-letter lowercase country code of the location (gb, us, in, ...)"
    )
    country_name: str | None = Field(
        None,
        description="Country the user stated or the text clearly implies, even if unsupported "
        "(e.g. Pakistan). Null only if the country truly cannot be told from the request.",
    )
    seniority: str | None = None
    work_mode: str | None = Field(None, description="remote / on-site / hybrid, if stated")
    currency: str | None = Field(None, description="Currency the user wants, if stated (ISO code)")


class IntakeResult(BaseModel):
    """Output of the intake step: the parsed request and a clarity verdict."""

    request: HiringRequest
    is_clear: bool = Field(
        description="True when role AND location are specific enough to search without guessing"
    )
    ambiguities: list[str] = Field(default_factory=list)
    questions: list[str] = Field(
        default_factory=list, description="1-3 targeted questions; empty when is_clear"
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Anything filled in from the remembered preferences instead of asking",
    )

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()][:3]


class AnswersResult(BaseModel):
    """Output of folding the user's answers back into the request."""

    request: HiringRequest
    assumptions: list[str] = Field(
        default_factory=list,
        description="Every guess made because an answer was vague or missing",
    )
    questions: list[str] = Field(default_factory=list, description="Only if role/location still unusable")

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[str]) -> list[str]:
        return [q.strip() for q in v if q and q.strip()][:3]


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str
    country_code: str
    max_days_old: int = Field(30, ge=1, le=365)
    target_postings: int = Field(100, ge=10, le=400)
    distance_km: int | None = Field(None, ge=1, le=200)
    rationale: str = ""

    @field_validator("title_variants")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for t in v:
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if not out:
            raise ValueError("no usable title variants")
        return out


class BroadenPlan(BaseModel):
    extra_title_variants: list[str] = Field(default_factory=list, max_length=3)
    broader_location: str | None = Field(
        None, description="A wider area containing the location (e.g. city -> state), or null"
    )
    reasoning: str = ""


# --------------------------------------------------------------------------- postings
class Posting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    currency: str = "USD"


class PostingExtract(BaseModel):
    id: str
    relevant: bool = Field(description="True if this posting is genuinely for the target role")
    skills: list[str] = Field(
        default_factory=list,
        description="Distinct skills/tools/technologies/certifications the posting asks for",
    )


class BatchExtraction(BaseModel):
    postings: list[PostingExtract]


# --------------------------------------------------------------------------- statistics
class Recency(BaseModel):
    median_age_days: float | None = None
    newest_age_days: float | None = None
    pct_last_14_days: float | None = None


class SalaryStats(BaseModel):
    currency: str
    period: str = "year"
    n_disclosed: int
    share_disclosed: float
    n_excluded_predicted: int = 0
    n_excluded_implausible: int = 0
    median: float
    p25: float
    p75: float
    minimum: float
    maximum: float


class EmployerCount(BaseModel):
    name: str
    postings: int


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float


class MarketStats(BaseModel):
    n_fetched: int
    n_after_dedupe: int
    n_relevant: int
    n_analysed: int  # postings whose skills were extracted by the LLM
    window_days: int
    currency: str
    recency: Recency = Recency()
    top_employers: list[EmployerCount] = []
    n_with_employer: int = 0
    salary: SalaryStats | None = None
    skills: list[SkillCount] = []


class Fact(BaseModel):
    """A citable finding computed in code. The LLM may pick and phrase facts, not invent them."""

    id: str
    dimension: Literal["demand", "compensation", "skills"]
    text: str
    n: int
    confidence: Confidence


# --------------------------------------------------------------------------- brief
class InsightDraft(BaseModel):
    evidence_id: str = Field(description="id of one Fact this insight is based on")
    statement: str = Field(description="One or two sentences; numbers copied from the fact only")


class BriefDraft(BaseModel):
    """What the LLM writes. Counts, confidence and the salary band are filled in by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(min_length=3, max_length=7)
    suggested_title: str
    lead_skills: list[str] = Field(min_length=1, max_length=8)
    outlook: Outlook
    outlook_reason: str = Field(description="One sentence")


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    postings_behind: int


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: str = "year"


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA] = []
    assumptions: list[str] = []
    postings_fetched: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    search_retries: int = 0
    warnings: list[str] = []


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: datetime
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    stats: MarketStats
