"""The graph state. Plain, JSON-compatible values only (dicts, lists, strings, numbers).

Pydantic models in talent_scout.schemas validate these dicts at node boundaries.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- inputs -----------------------------------------------------------------------------
    raw_request: str  # what the user typed, e.g. "Engineer, Texas"
    review_plan: bool  # if True, pause a second time so the user can approve/edit the search plan

    # ---- long-term memory (LangGraph Store) --------------------------------------------------
    preferences: dict  # what the Store remembered about this user: country_code, currency, last request

    # ---- intake and the human-in-the-loop pause ---------------------------------------------
    request: dict  # HiringRequest: role, location, country_code, seniority, work_mode, currency
    questions: list[str]  # 1-3 clarifying questions currently pending (empty = request is clear)
    qa: list[dict]  # every {question, answer} exchange, kept for the brief's run notes
    clarify_rounds: int  # how many times we have paused to ask (capped to avoid endless loops)

    # ---- search plan and fetching -----------------------------------------------------------
    plan: dict  # SearchPlan: title_variants, location, country_code, max_days_old, target_postings
    search_attempt: int  # broadening retries used so far (0, 1, 2)
    n_raw_fetched: int  # postings returned by the API across all calls, before deduplication
    fetched: list[dict]  # deduplicated postings (Posting), accumulated across retries
    postings: list[dict]  # the subset relevant to the role, newest first, capped at MAX_POSTINGS
    fetch_fatal: bool  # the jobs API cannot be used at all (e.g. bad key): stop retrying

    # ---- analysis (fan-out / fan-in) --------------------------------------------------------
    batches: list[list[str]]  # posting ids grouped into LLM-sized batches
    batch_results: Annotated[list[dict], operator.add]  # one per batch; reducer merges Send() results
    stats: dict  # MarketStats, computed in code
    facts: list[dict]  # Fact list, computed in code; the brief may only cite these

    # ---- outputs ----------------------------------------------------------------------------
    brief: dict  # MarketBrief
    brief_markdown: str

    # ---- run notes accumulators -------------------------------------------------------------
    assumptions: Annotated[list[str], operator.add]  # guesses the agent made
    warnings: Annotated[list[str], operator.add]  # failures it recovered from
