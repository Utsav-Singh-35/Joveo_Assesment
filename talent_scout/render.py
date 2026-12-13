"""Render a MarketBrief as readable Markdown."""

from __future__ import annotations

from .schemas import MarketBrief


def _money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def to_markdown(b: MarketBrief) -> str:
    out = [f"# Talent Market Brief: {b.role}, {b.location}", ""]
    out += [f"_Generated {b.generated_at:%Y-%m-%d %H:%M} UTC_", ""]

    out += ["## Summary", b.summary, ""]

    out += ["## Insights"]
    for i in b.insights:
        out.append(f"- **[{i.confidence}]** {i.statement} _(based on {i.postings_behind} postings)_")
    out.append("")

    r = b.recommendations
    out += ["## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        sb = r.salary_band
        out.append(
            f"- **Salary band:** {_money(sb.low, sb.currency)} to {_money(sb.high, sb.currency)} "
            f"per {sb.period} (middle 50% of postings that disclose pay)"
        )
    else:
        out.append("- **Salary band:** not available (no usable pay data in the postings)")
    out.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    out.append("")

    o = b.hiring_outlook
    out += ["## Hiring outlook", f"**{o.rating}**: {o.reason}", ""]

    n = b.run_notes
    out += ["## Run notes"]
    if n.questions_asked:
        out.append("**Questions asked and answers given**")
        for qa in n.questions_asked:
            out.append(f"- Q: {qa.question}  \n  A: {qa.answer}")
    else:
        out.append("- No clarifying questions were needed.")
    out += [
        f"- Postings: {n.postings_fetched} fetched, {n.postings_after_dedupe} after de-duplication, "
        f"{n.postings_relevant} relevant, {n.postings_analysed} analysed for skills.",
        f"- Search broadened {n.search_retries} time(s).",
    ]
    for a in n.assumptions:
        out.append(f"- Assumption: {a}")
    for w in n.warnings:
        out.append(f"- Warning: {w}")
    out.append("")

    if b.stats.top_employers:
        out += ["## Appendix: top employers", "| Employer | Postings |", "|---|---|"]
        out += [f"| {e.name} | {e.postings} |" for e in b.stats.top_employers]
        out.append("")
    if b.stats.skills:
        out += ["## Appendix: skills", "| Skill | Postings | Share |", "|---|---|---|"]
        out += [f"| {s.skill} | {s.postings} | {s.share * 100:.0f}% |" for s in b.stats.skills]
        out.append("")
    return "\n".join(out)
