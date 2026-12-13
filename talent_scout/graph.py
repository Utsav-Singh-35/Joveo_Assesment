"""Wire nodes and routing into a LangGraph StateGraph.

START -> load_memory -> intake --(clear?)--> plan_search -> [approve_plan] -> fetch_postings
                  \\--no--> clarify (INTERRUPT) -> apply_answers --(still unclear?)--> clarify
fetch_postings --(enough?)--> prepare_analysis --fan_out (Send)--> analyze_batch x N -> aggregate
              \\--no, <=2 retries--> broaden_search -> fetch_postings
aggregate -> write_brief -> save_memory -> END
"""

from __future__ import annotations

import uuid

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from . import config, memory, nodes
from .state import ScoutState


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    """Compile the agent. The checkpointer holds each run's state; the store holds user memory."""
    g = StateGraph(ScoutState)

    g.add_node("load_memory", nodes.load_memory)
    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("apply_answers", nodes.apply_answers)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("approve_plan", nodes.approve_plan)
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyze_batch", nodes.analyze_batch)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief)
    g.add_node("save_memory", nodes.save_memory)

    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "intake")

    # Decision 1: request clear? -> skip, or pause and ask.
    g.add_conditional_edges(
        "intake", nodes.route_after_intake, {"clarify": "clarify", "plan_search": "plan_search"}
    )
    g.add_edge("clarify", "apply_answers")
    g.add_conditional_edges(
        "apply_answers",
        nodes.route_after_answers,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )

    # Optional second pause: approve / edit the plan.
    g.add_conditional_edges(
        "plan_search",
        nodes.route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    g.add_edge("approve_plan", "fetch_postings")

    # Decision 2: enough postings? -> analyse, or broaden and fetch again (max 2 retries).
    g.add_conditional_edges(
        "fetch_postings",
        nodes.enough_postings,
        {"prepare_analysis": "prepare_analysis", "broaden_search": "broaden_search"},
    )
    g.add_edge("broaden_search", "fetch_postings")

    # Fan-out: one parallel analyze_batch per batch; fan-in at aggregate.
    g.add_conditional_edges("prepare_analysis", nodes.fan_out, ["analyze_batch", "aggregate"])
    g.add_edge("analyze_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "save_memory")
    g.add_edge("save_memory", END)

    return g.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store if store is not None else memory.default_store(),
    )


def new_run_config(thread_id: str | None = None, user_id: str | None = None) -> dict:
    """Config for one run. The thread_id lets a paused run resume where it stopped; the user_id
    selects whose long-term memory (Store namespace) is read and written."""
    return {
        "configurable": {"thread_id": thread_id or uuid.uuid4().hex, "user_id": user_id or ""},
        "max_concurrency": config.MAX_PARALLEL_BATCHES,
    }
