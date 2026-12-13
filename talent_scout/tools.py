"""LangChain tools bound to the model in the fetch step."""

from __future__ import annotations

from langchain_core.tools import tool

from . import adzuna


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(
    title: str,
    location: str,
    country: str,
    max_days_old: int = 30,
    pages: int = 1,
    distance_km: int | None = None,
) -> tuple[str, dict]:
    """Search real job postings on the Adzuna jobs API, newest first.

    Args:
        title: Job title to search for (matched against posting titles), e.g. "Data Analyst".
        location: City, state or region, e.g. "Bangalore" or "Texas".
        country: Two-letter lowercase country code of the location, e.g. "in", "us", "gb".
        max_days_old: Only postings published within this many days.
        pages: Pages of up to 50 postings to fetch (1-8). Each page is one billable API call, so use 1 unless the plan needs more than 50 postings per title.
        distance_km: Optional search radius around the location.

    Returns:
        A short summary. The full postings are collected by the agent separately.
    """
    result = adzuna.search_postings(
        title=title,
        location=location,
        country=country,
        max_days_old=max_days_old,
        pages=pages,
        distance_km=distance_km,
    )
    n = len(result["postings"])
    summary = (
        f"Fetched {n} postings for title='{title}' location='{location}' country='{country}' "
        f"within {max_days_old} days. Total matching in API: {result['total_available']}."
    )
    if result["error"]:
        summary += f" ERROR: {result['error']}."
    return summary, result


TOOLS = [search_jobs]
