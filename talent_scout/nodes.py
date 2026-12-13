"""Graph nodes and routing functions.

Nodes take the state and return a partial update. Routing functions (route_*, enough_postings,
fan_out) decide the next step and are used as conditional edges in graph.py.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from . import analysis, config, llm, memory, prompts
from .brief import assemble_brief, build_run_notes
from .llm import LLMError
from .render import to_markdown
from .schemas import (
    AnswersResult,
    BatchExtraction,
    BriefDraft,
    BroadenPlan,
    Fact,
    HiringRequest,
    IntakeResult,
    MarketStats,
    Posting,
    SearchPlan,
)
from .state import ScoutState
from .tools import TOOLS

log = logging.getLogger(__name__)

MAX_CLARIFY_ROUNDS = 2
TOOL_MAP = {t.name: t for t in TOOLS}


# =========================================================================== long-term memory
def _user_id(config: RunnableConfig) -> str | None:
    return (config.get("configurable") or {}).get("user_id")


def load_memory(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """Read this user's remembered preferences from the Store (empty if no user or no store)."""
    return {"preferences": memory.load(store, _user_id(config))}


def save_memory(state: ScoutState, config: RunnableConfig, *, store: BaseStore) -> dict:
    """Write updated preferences back to the Store once the run has produced a brief."""
    if memory.clean_user_id(_user_id(config)) is None:
        return {}
    prefs = memory.update_preferences(state.get("preferences", {}), state.get("request", {}))
    memory.save(store, _user_id(config), prefs)
    return {"preferences": prefs}


def _apply_preferences(req: HiringRequest, prefs: dict) -> list[str]:
    """Fill gaps in the request from remembered preferences. Never overrides what the user said."""
    notes: list[str] = []
    if not prefs:
        return notes
    # Only when no country was named at all; a stated (even unsupported) country always wins.
    if req.location and not req.country_code and not req.country_name:
        country = prefs.get("country_code")
        if not country and prefs.get("currency"):  # infer the market from a remembered currency
            matches = [c for c, cur in analysis.COUNTRY_CURRENCY.items() if cur == prefs["currency"]]
            country = matches[0] if len(matches) == 1 else None
        if country in analysis.COUNTRY_CURRENCY:
            req.country_code = country
            notes.append(f"Used remembered country '{country}' for '{req.location}' instead of asking.")
    if not req.currency and prefs.get("currency"):
        req.currency = prefs["currency"]
        notes.append(f"Used remembered currency preference {req.currency}.")
    return notes


# =========================================================================== intake + clarify
def _missing(req: HiringRequest) -> list[str]:
    gaps = []
    if not (req.role and req.role.strip()):
        gaps.append("role")
    if not (req.location and req.location.strip()):
        gaps.append("location")
    elif req.country_code not in analysis.COUNTRY_CURRENCY:
        gaps.append("country")
    return gaps


def _default_questions(gaps: list[str]) -> list[str]:
    qs = {
        "role": "Which job title or role do you want to hire for?",
        "location": "Which city (or region) should we search in?",
        "country": "Which country is that location in? "
        f"(supported: {', '.join(analysis.SUPPORTED_COUNTRIES)})",
    }
    return [qs[g] for g in gaps]


def intake(state: ScoutState) -> dict:
    """Parse the free-text request into a typed HiringRequest and judge whether it is clear."""
    prefs = state.get("preferences") or {}
    user = f"Hiring request: {state['raw_request']}"
    if prefs:
        shown = {k: prefs[k] for k in ("country_code", "currency") if prefs.get(k)}
        user += f"\nRemembered preferences: {json.dumps(shown)}"
    result: IntakeResult = llm.structured(IntakeResult, prompts.INTAKE_SYSTEM, user)
    memory_notes = _apply_preferences(result.request, prefs)  # deterministic, not left to the model
    # Do not trust the model's "clear" verdict if mandatory fields are actually missing.
    gaps = _missing(result.request)
    questions = result.questions
    if gaps and not questions:
        questions = _default_questions(gaps)
    if gaps:
        result.is_clear = False
    if result.is_clear:
        questions = []
    elif not questions:
        questions = _default_questions(gaps) or ["Could you describe the role and location more specifically?"]
    return {
        "request": result.request.model_dump(),
        "questions": questions,
        "qa": [],
        "clarify_rounds": 0,
        "search_attempt": 0,
        "n_raw_fetched": 0,
        "fetched": [],
        "postings": [],
        "fetch_fatal": False,
        "assumptions": list(dict.fromkeys(result.assumptions + memory_notes)),
    }


def route_after_intake(state: ScoutState) -> str:
    """Decision 1: is the request clear? If not, pause and ask."""
    return "clarify" if state.get("questions") else "plan_search"


def _normalise_answers(reply, questions: list[str]) -> list[str]:
    """Accept a string, a list (one per question) or a {question: answer} dict."""
    if isinstance(reply, dict):
        answers = [str(reply.get(q, "")).strip() for q in questions]
    elif isinstance(reply, (list, tuple)):
        answers = [str(a).strip() for a in reply][: len(questions)]
        answers += [""] * (len(questions) - len(answers))
    else:
        text = str(reply or "").strip()
        answers = [text] + [""] * (len(questions) - 1) if len(questions) > 1 else [text]
    return [a or "(no answer given)" for a in answers]


def clarify(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP pause. Execution stops here and the questions go to the caller.

    interrupt() raises on the first pass; when the caller resumes with Command(resume=...), LangGraph
    re-runs this node from the top and interrupt() returns the user's reply. Nothing before the
    interrupt has side effects, so re-running is safe.
    """
    questions = state["questions"]
    reply = interrupt({"type": "clarify", "questions": questions})
    answers = _normalise_answers(reply, questions)
    qa = list(state.get("qa", [])) + [
        {"question": q, "answer": a} for q, a in zip(questions, answers)
    ]
    return {"qa": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


def apply_answers(state: ScoutState) -> dict:
    """Fold the user's answers into the request; record assumptions for vague answers."""
    exchange = "\n".join(
        f"Q: {x['question']}\nA: {x['answer']}" for x in state["qa"][-len(state["questions"]) :]
    )
    user = (
        f"Original request: {state['raw_request']}\n"
        f"Current structured request: {json.dumps(state['request'])}\n\n{exchange}"
    )
    result: AnswersResult = llm.structured(AnswersResult, prompts.ANSWERS_SYSTEM, user)
    gaps = _missing(result.request)
    questions = [] if not gaps else (result.questions or _default_questions(gaps))
    return {
        "request": result.request.model_dump(),
        "questions": questions,
        "assumptions": result.assumptions,
    }


def route_after_answers(state: ScoutState) -> str:
    """Ask again only if still unusable and we have not already asked twice."""
    if state.get("questions") and state.get("clarify_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "plan_search"


# =========================================================================== plan
def plan_search(state: ScoutState) -> dict:
    req = HiringRequest(**state["request"])
    assumptions: list[str] = []
    warnings: list[str] = []

    # Last-resort defaults if the user stayed vague through every round of questions.
    if not req.role:
        req.role = state["raw_request"].strip()
        assumptions.append(f"Role not clarified; used the raw request text '{req.role}'.")
    if not req.location:
        req.location = ""
        assumptions.append("Location not clarified; searched the whole country.")
    if req.country_code not in analysis.COUNTRY_CURRENCY:
        req.country_code = "us"
        assumptions.append("Country not clarified; assumed the United States.")

    currency = analysis.COUNTRY_CURRENCY[req.country_code]
    if req.currency and req.currency.upper() != currency:
        assumptions.append(
            f"Requested currency {req.currency.upper()} not applied: postings are in {currency} "
            "and no exchange-rate conversion is done. All figures are in "
            f"{currency}, per year."
        )

    try:
        plan: SearchPlan = llm.structured(
            SearchPlan,
            prompts.PLAN_SYSTEM,
            f"Hiring request: {req.model_dump_json()}\nCountry code: {req.country_code}",
        )
        plan = plan.model_copy(update={"location": req.location or "", "country_code": req.country_code})
    except LLMError as e:
        warnings.append(f"Planner LLM failed ({e}); used a minimal plan with the requested title only.")
        plan = SearchPlan(
            title_variants=[req.role],
            location=req.location or "",
            country_code=req.country_code,
        )
    return {
        "request": req.model_dump(),
        "plan": plan.model_dump(),
        "assumptions": assumptions,
        "warnings": warnings,
    }


def route_after_plan(state: ScoutState) -> str:
    return "approve_plan" if state.get("review_plan") else "fetch_postings"


def approve_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the plan before any API calls.

    Resume with True / "yes" / {"approved": true} to accept, or with a dict of SearchPlan fields
    (e.g. {"max_days_old": 60, "title_variants": [...]}) to edit.
    """
    reply = interrupt({"type": "approve_plan", "plan": state["plan"]})
    if isinstance(reply, dict) and not reply.get("approved") and len(reply) > 0:
        edits = {k: v for k, v in reply.items() if k in SearchPlan.model_fields}
        if edits:
            try:
                plan = SearchPlan(**{**state["plan"], **edits})
                return {
                    "plan": plan.model_dump(),
                    "assumptions": [f"User edited the search plan: {sorted(edits)}."],
                }
            except ValueError as e:
                return {"warnings": [f"Plan edit rejected ({str(e)[:120]}); kept the original plan."]}
    return {}


# =========================================================================== fetch
def _run_tool(call: dict, plan: SearchPlan) -> ToolMessage:
    """Run one model-requested tool call. The plan's country is authoritative."""
    args = dict(call.get("args", {}))
    args["country"] = plan.country_code
    args.setdefault("location", plan.location)
    call = {**call, "args": args, "type": "tool_call"}
    tool = TOOL_MAP.get(call["name"])
    if tool is None:
        return ToolMessage(f"Unknown tool {call['name']}", tool_call_id=call["id"], status="error")
    try:
        return tool.invoke(call)
    except Exception as e:  # bad arguments from the model must not crash the run
        return ToolMessage(f"Tool error: {str(e)[:200]}", tool_call_id=call["id"], status="error")


def fetch_postings(state: ScoutState) -> dict:
    """Let the model call the jobs tool, then dedupe and filter what came back."""
    plan = SearchPlan(**state["plan"])
    prior = [Posting(**p) for p in state.get("fetched", [])]
    attempt = state.get("search_attempt", 0)
    warnings: list[str] = []

    messages = [
        SystemMessage(prompts.FETCH_SYSTEM),
        HumanMessage(
            f"Search plan: {plan.model_dump_json()}\n"
            f"Attempt {attempt + 1}. Relevant postings collected so far: {len(state.get('postings', []))}."
        ),
    ]
    results: list[dict] = []
    calls = 0
    try:
        for _ in range(config.MAX_TOOL_ROUNDS):
            ai = llm.chat_with_tools(messages, TOOLS)
            messages.append(ai)
            if not ai.tool_calls:
                break
            for call in ai.tool_calls:
                if calls >= config.MAX_TOOL_CALLS:
                    messages.append(
                        ToolMessage("Skipped: tool-call budget used.", tool_call_id=call["id"])
                    )
                    continue
                calls += 1
                msg = _run_tool(call, plan)
                messages.append(msg)
                if isinstance(msg.artifact, dict):
                    results.append(msg.artifact)
    except LLMError as e:
        warnings.append(f"Fetch step: model could not drive the tool ({e}).")

    if calls == 0:  # model made no usable tool calls: fall back to a direct, plan-driven fetch
        warnings.append("Model made no tool calls; fell back to fetching the plan's titles directly.")
        for title in plan.title_variants[:2]:
            msg = _run_tool(
                {
                    "name": "search_jobs", "id": "fallback",
                    "args": {"title": title, "max_days_old": plan.max_days_old,
                             "pages": 1, "distance_km": plan.distance_km},
                },
                plan,
            )  # fmt: skip
            if isinstance(msg.artifact, dict):
                results.append(msg.artifact)

    new_raw: list[Posting] = []
    fatal = state.get("fetch_fatal", False)
    for r in results:
        for p in r["postings"]:
            try:
                new_raw.append(Posting(**p))
            except ValueError:
                warnings.append("Dropped one malformed posting.")
        if r["error"]:
            warnings.append(f"Jobs API: {r['error']}")
        fatal = fatal or r["fatal"]
        if r["skipped_rows"]:
            warnings.append(f"Skipped {r['skipped_rows']} unparseable rows from the jobs API.")

    fresh = analysis.dedupe(new_raw, existing=prior)
    fetched = prior + fresh
    relevant = analysis.filter_relevant(fetched, plan.title_variants)
    relevant.sort(key=lambda p: p.created.timestamp() if p.created else 0, reverse=True)

    if len(relevant) > config.MAX_POSTINGS:
        warnings.append(
            f"{len(relevant)} relevant postings found; only the newest {config.MAX_POSTINGS} were analysed."
        )
    return {
        "fetched": [p.model_dump(mode="json") for p in fetched],
        "postings": [p.model_dump(mode="json") for p in relevant[: config.MAX_POSTINGS]],
        "n_raw_fetched": state.get("n_raw_fetched", 0) + len(new_raw),
        "fetch_fatal": fatal,
        "warnings": list(dict.fromkeys(warnings)),
    }


def enough_postings(state: ScoutState) -> str:
    """Decision 2: enough relevant postings? If not, broaden and fetch again (at most twice)."""
    plan = SearchPlan(**state["plan"])
    need = min(config.MIN_POSTINGS, plan.target_postings)
    if state.get("fetch_fatal"):  # retrying cannot fix bad credentials
        return "prepare_analysis"
    if len(state.get("postings", [])) >= need:
        return "prepare_analysis"
    if state.get("search_attempt", 0) >= config.MAX_BROADEN_RETRIES:
        return "prepare_analysis"
    return "broaden_search"


def broaden_search(state: ScoutState) -> dict:
    """Widen the plan: more time, synonym titles, and on the last retry a wider location."""
    plan = SearchPlan(**state["plan"])
    attempt = state.get("search_attempt", 0)
    n = len(state.get("postings", []))
    update: dict = {"max_days_old": min(plan.max_days_old * 2, 180)}
    notes = [f"Only {n} relevant postings; widened date window to {update['max_days_old']} days."]

    try:
        b: BroadenPlan = llm.structured(
            BroadenPlan,
            prompts.BROADEN_SYSTEM,
            f"Role/plan: {plan.model_dump_json()}\nRelevant postings found: {n}\n"
            f"Retry number {attempt + 1} of {config.MAX_BROADEN_RETRIES}.",
        )
        tried = {t.lower() for t in plan.title_variants}
        extra = [t for t in b.extra_title_variants if t.lower() not in tried]
        if extra:
            update["title_variants"] = (plan.title_variants + extra)[:6]
            notes.append(f"Added title variants: {', '.join(extra)}.")
        if attempt + 1 >= config.MAX_BROADEN_RETRIES and b.broader_location:
            update["location"] = b.broader_location
            update["distance_km"] = None
            notes.append(
                f"Widened location from '{plan.location}' to '{b.broader_location}'; "
                "postings may come from outside the original location."
            )
    except LLMError as e:
        notes.append(f"Could not ask the model for broader terms ({e}); only widened the dates.")

    new_plan = plan.model_copy(update=update)
    return {
        "plan": new_plan.model_dump(),
        "search_attempt": attempt + 1,
        "assumptions": [f"Search retry {attempt + 1}: " + " ".join(notes)],
    }


# =========================================================================== analysis
def prepare_analysis(state: ScoutState) -> dict:
    ids = [p["id"] for p in state.get("postings", [])]
    return {"batches": analysis.batches(ids, config.BATCH_SIZE)}


def fan_out(state: ScoutState):
    """Send one analysis task per batch; they run in parallel and fan back in at `aggregate`."""
    by_id = {p["id"]: p for p in state.get("postings", [])}
    role = state["request"].get("role") or ""
    sends = [
        Send(
            "analyze_batch",
            {"batch_index": i, "role": role, "postings": [by_id[x] for x in ids]},
        )
        for i, ids in enumerate(state.get("batches", []))
    ]
    return sends or "aggregate"


def _format_batch(role: str, postings: list[dict]) -> str:
    lines = [f"Target role: {role}\n"]
    for p in postings:
        desc = " ".join((p.get("description") or "").split())[: config.DESCRIPTION_CHARS]
        lines.append(f"### id: {p['id']}\nTitle: {p['title']}\nCompany: {p.get('company')}\n{desc}\n")
    return "\n".join(lines)


def analyze_batch(payload: dict) -> dict:
    """Extract relevance and skills for one batch. A failed batch is recorded, not fatal."""
    postings = payload["postings"]
    ids = [p["id"] for p in postings]
    result = {"batch_index": payload["batch_index"], "extractions": [], "error": None}
    try:
        extraction: BatchExtraction = llm.structured(
            BatchExtraction, prompts.ANALYZE_SYSTEM, _format_batch(payload["role"], postings)
        )
        kept, missing = analysis.validate_extraction(extraction, ids)
        result["extractions"] = [e.model_dump() for e in kept]
        if missing:
            result["error"] = f"model skipped {len(missing)} of {len(ids)} postings"
    except LLMError as e:
        result["error"] = f"analysis failed after retries ({e}); {len(ids)} postings not analysed"
    return {"batch_results": [result]}


def aggregate(state: ScoutState) -> dict:
    """Fan-in: merge batch results and compute every number in code."""
    plan = SearchPlan(**state["plan"])
    postings = [Posting(**p) for p in state.get("postings", [])]
    skills_by_id, irrelevant, errors = analysis.merge_extractions(state.get("batch_results", []))
    kept = [p for p in postings if p.id not in irrelevant]
    warnings = list(errors)
    if irrelevant:
        warnings.append(f"{len(irrelevant)} postings were judged off-target by the model and excluded.")
    stats = analysis.compute_stats(
        n_fetched=state.get("n_raw_fetched", 0),
        n_after_dedupe=len(state.get("fetched", [])),
        postings=kept,
        skills_by_id=skills_by_id,
        window_days=plan.max_days_old,
        currency=analysis.COUNTRY_CURRENCY[plan.country_code],
    )
    return {
        "stats": stats.model_dump(mode="json"),
        "facts": [f.model_dump() for f in analysis.build_facts(stats)],
        "postings": [p.model_dump(mode="json") for p in kept],  # evidence = postings behind the stats
        "warnings": warnings,
    }


# =========================================================================== brief
def write_brief(state: ScoutState) -> dict:
    stats = MarketStats(**state["stats"])
    facts = [Fact(**f) for f in state["facts"]]
    req = state["request"]
    role, location = req.get("role") or "", req.get("location") or "(whole country)"
    warnings = list(dict.fromkeys(state.get("warnings", [])))  # drop repeats from retries

    draft: BriefDraft | None = None
    if stats.n_relevant > 0:
        user = json.dumps(
            {
                "role": role,
                "location": location,
                "facts": [f.model_dump(exclude={"confidence"}) for f in facts],
                "skills_available": [s.skill for s in stats.skills],
                "signals": {
                    "relevant_postings": stats.n_relevant,
                    "employers_with_postings": stats.n_with_employer,
                    "pct_posted_last_14_days": stats.recency.pct_last_14_days,
                },
            },
            indent=1,
        )
        try:
            draft = llm.structured(BriefDraft, prompts.BRIEF_SYSTEM, user)
        except LLMError as e:
            warnings.append(f"Brief writer failed ({e}); produced a templated brief instead.")

    notes = build_run_notes(
        qa=state.get("qa", []),
        assumptions=list(state.get("assumptions", [])),
        warnings=warnings,
        stats=stats,
        retries=state.get("search_attempt", 0),
    )
    if stats.n_relevant < config.MIN_POSTINGS:
        notes.warnings.append(
            f"Only {stats.n_relevant} relevant postings were found (target {config.MIN_POSTINGS}); "
            "treat all findings as directional."
        )
    brief = assemble_brief(
        role=role, location=location, stats=stats, facts=facts, draft=draft, notes=notes
    )
    return {"brief": brief.model_dump(mode="json"), "brief_markdown": to_markdown(brief)}
