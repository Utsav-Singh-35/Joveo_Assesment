"""Assemble the final brief: LLM wording + code-computed numbers, with grounding checks."""

from __future__ import annotations

from datetime import datetime, timezone

from . import analysis
from .schemas import (
    BriefDraft,
    Fact,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketStats,
    QA,
    Recommendations,
    RunNotes,
    SalaryBand,
)

MIN_INSIGHTS = 3


def _round_money(v: float) -> float:
    return float(round(v, -3)) if v >= 10_000 else float(round(v))


def salary_band(stats: MarketStats) -> SalaryBand | None:
    s = stats.salary
    if not s:
        return None
    return SalaryBand(
        low=_round_money(s.p25), high=_round_money(s.p75), currency=s.currency, period=s.period
    )


def deterministic_summary(role: str, location: str, stats: MarketStats) -> str:
    if stats.n_relevant == 0:
        return (
            f"No relevant postings for {role} in {location} were found in the last "
            f"{stats.window_days} days, so no market conclusions can be drawn."
        )
    text = (
        f"{stats.n_relevant} relevant postings for {role} in {location} were found in the last "
        f"{stats.window_days} days."
    )
    if stats.salary:
        s = stats.salary
        text += (
            f" {s.share_disclosed * 100:.0f}% disclose pay, with a median of "
            f"{s.currency} {s.median:,.0f} per year."
        )
    return text


def _fallback_outlook(stats: MarketStats, why: str) -> HiringOutlook:
    return HiringOutlook(
        rating="Competitive",
        reason=(
            f"Neutral default rating ({why}); based on {stats.n_relevant} postings, treat as "
            "unverified."
        ),
    )


def build_run_notes(
    *, qa: list[dict], assumptions: list[str], warnings: list[str], stats: MarketStats, retries: int
) -> RunNotes:
    return RunNotes(
        questions_asked=[QA(**x) for x in qa],
        assumptions=assumptions,
        postings_fetched=stats.n_fetched,
        postings_after_dedupe=stats.n_after_dedupe,
        postings_relevant=stats.n_relevant,
        postings_analysed=stats.n_analysed,
        search_retries=retries,
        warnings=warnings,
    )


def assemble_brief(
    *,
    role: str,
    location: str,
    stats: MarketStats,
    facts: list[Fact],
    draft: BriefDraft | None,
    notes: RunNotes,
) -> MarketBrief:
    """Merge the LLM draft with code-computed evidence.

    - Insight confidence and posting counts come from the Fact, never from the model.
    - A statement containing a number not found in the facts is replaced by the fact's own text.
    - The salary band always comes from the computed quartiles.
    """
    by_id = {f.id: f for f in facts}
    allowed_text = " ".join(f.text for f in facts) + " " + deterministic_summary(role, location, stats)
    warnings = list(notes.warnings)

    insights: list[Insight] = []
    used: set[str] = set()
    if draft:
        for d in draft.insights:
            fact = by_id.get(d.evidence_id)
            if not fact or fact.id in used:
                continue
            used.add(fact.id)
            statement = d.statement.strip()
            if not analysis.numbers_grounded(statement, allowed_text):
                warnings.append(f"Insight on '{fact.id}' contained an unsupported number; replaced.")
                statement = fact.text
            insights.append(
                Insight(statement=statement, confidence=fact.confidence, postings_behind=fact.n)
            )
    for f in facts:  # top up so every brief carries at least a few insights
        if len(insights) >= MIN_INSIGHTS:
            break
        if f.id not in used:
            used.add(f.id)
            insights.append(Insight(statement=f.text, confidence=f.confidence, postings_behind=f.n))

    # summary and outlook
    if draft and analysis.numbers_grounded(draft.summary, allowed_text):
        summary = draft.summary.strip()
    else:
        if draft:
            warnings.append("Model summary contained an unsupported number; used a templated one.")
        summary = deterministic_summary(role, location, stats)

    if draft and analysis.numbers_grounded(draft.outlook_reason, allowed_text):
        outlook = HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason.strip())
    else:
        why = "model output unavailable" if not draft else "model reason had unsupported numbers"
        if stats.n_relevant == 0:
            why = "no postings found"
        outlook = _fallback_outlook(stats, why)

    # recommendations
    known = {s.skill for s in stats.skills}
    lead = [s for s in (draft.lead_skills if draft else []) if s in known]
    for s in stats.skills:  # fill from the data if the model picked unknown or too few skills
        if len(lead) >= 5:
            break
        if s.skill not in lead:
            lead.append(s.skill)
    title = (draft.suggested_title.strip() if draft and draft.suggested_title.strip() else role)

    notes = notes.model_copy(update={"warnings": warnings})
    return MarketBrief(
        role=role,
        location=location,
        generated_at=datetime.now(timezone.utc),
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_title=title, salary_band=salary_band(stats), top_skills=lead[:6]
        ),
        hiring_outlook=outlook,
        run_notes=notes,
        stats=stats,
    )
