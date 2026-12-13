"""Helpers shared by the CLI and the web UI: start a run, detect a pause, resume, save output."""

from __future__ import annotations

import json
from pathlib import Path

from langgraph.types import Command

from . import memory
from .graph import build_graph, new_run_config


class Run:
    """One agent run on one thread. `pending` is the interrupt payload while paused, else None."""

    def __init__(self, graph=None, thread_id: str | None = None, user_id: str | None = None):
        self.graph = graph or build_graph()
        self.user_id = user_id
        self.config = new_run_config(thread_id, user_id)
        self.pending: dict | None = None
        self.result: dict = {}

    @property
    def thread_id(self) -> str:
        return self.config["configurable"]["thread_id"]

    def _record(self, out: dict) -> None:
        interrupts = out.get("__interrupt__")
        self.pending = interrupts[0].value if interrupts else None
        if not interrupts:
            self.result = out

    def start(self, raw_request: str, review_plan: bool = False) -> None:
        self._record(
            self.graph.invoke({"raw_request": raw_request, "review_plan": review_plan}, self.config)
        )

    def resume(self, reply) -> None:
        """Resume the paused thread with the user's reply (Command(resume=...))."""
        self._record(self.graph.invoke(Command(resume=reply), self.config))

    @property
    def preferences(self) -> dict:
        """What the Store currently remembers about this run's user."""
        return memory.load(self.graph.store, self.user_id)

    @property
    def done(self) -> bool:
        return self.pending is None and "brief" in self.result


def check_credentials() -> list[str]:
    """Return a list of human-readable config problems (empty if ready to run)."""
    import os

    from . import config

    problems = []
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        problems.append("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env (free key at developer.adzuna.com).")
    provider = config.LLM_MODEL.split(":", 1)[0]
    key = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "google_genai": "GOOGLE_API_KEY"}.get(provider)
    if key and not os.getenv(key):
        problems.append(f"Set {key} in .env for LLM_MODEL={config.LLM_MODEL}.")
    return problems


def save_outputs(result: dict, out_dir: str | Path) -> Path:
    """Write brief.json, brief.md, questions.json and evidence.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(result["brief"], indent=2), encoding="utf-8")
    (out / "brief.md").write_text(result["brief_markdown"], encoding="utf-8")
    (out / "questions.json").write_text(
        json.dumps(result.get("qa", []), indent=2), encoding="utf-8"
    )
    # Audit trail: the postings behind the numbers (title, employer, pay, link), no descriptions.
    evidence = [
        {k: p.get(k) for k in ("id", "title", "company", "location", "created", "salary_min", "salary_max", "salary_is_predicted", "url")}
        for p in result.get("postings", [])
    ]
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return out
