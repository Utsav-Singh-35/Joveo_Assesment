"""End-to-end graph tests with a fake LLM and a fake jobs API (no network, no keys)."""

import json
import re
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage

from talent_scout import adzuna, config, llm
from talent_scout.runner import Run
from talent_scout.schemas import (
    AnswersResult, BatchExtraction, BriefDraft, BroadenPlan, HiringRequest, InsightDraft,
    IntakeResult, PostingExtract, SearchPlan,
)  # fmt: skip


class World:
    """Test double for the outside world. Tweak attributes per test."""

    def __init__(self):
        self.n_results = 60  # postings the fake API has per title search
        self.fail_with = None  # e.g. 500 to simulate an outage
        self.bad_brief = False
        self.api_calls = 0
        self.questions_asked = 0
        self.tool_calls_made = True
        self.pages = 2  # pages the fake model asks for per title

    # ---- fake Adzuna HTTP layer
    def get(self, url, params):
        self.api_calls += 1
        if self.fail_with == "auth":
            raise adzuna.JobsAPIError("bad credentials", fatal=True)
        if self.fail_with == "down":
            raise adzuna.JobsAPIError("gave up after 4 attempts: HTTP 500")
        page = int(url.rsplit("/", 1)[1])
        title = params["title_only"]
        total = self.n_results
        start = (page - 1) * 50
        results = []
        for i in range(start, min(start + 50, total)):
            results.append({
                "id": f"{title.replace(' ', '_')}-{i}",
                "title": f"{title} {i}",  # unique title so content-dedupe keeps all of them
                "company": {"display_name": f"Employer {i % 7}"},
                "location": {"display_name": f"Place {i}"},
                "description": "Needs SQL, Postgres and Excel.",
                "created": (datetime.now(timezone.utc) - timedelta(days=i % 20)).isoformat(),
                "redirect_url": "https://example.com",
                "salary_min": 1_000_000 + 10_000 * i if i % 2 == 0 else None,
                "salary_max": 1_200_000 + 10_000 * i if i % 2 == 0 else None,
                "salary_is_predicted": "0",
            })  # fmt: skip
        results.append({"id": None, "title": None})  # a broken row
        return {"count": total, "results": results}

    # ---- fake LLM
    def structured(self, schema, system, user):
        if schema is IntakeResult:
            if "Engineer" in user:
                return IntakeResult(
                    request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
                    is_clear=False, questions=["Which kind of engineer?", "Which city in Texas?"],
                )  # fmt: skip
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in"),
                is_clear=True,
            )
        if schema is AnswersResult:
            self.questions_asked += 1
            return AnswersResult(
                request=HiringRequest(role="Software Engineer", location="Austin", country_code="us"),
                assumptions=["Assumed Austin because the answer was vague."],
            )  # fmt: skip
        if schema is SearchPlan:
            role = json.loads(re.search(r"\{.*\}", user).group(0))["role"]
            return SearchPlan(title_variants=[role, f"Senior {role}"], location="x", country_code="zz")
        if schema is BroadenPlan:
            return BroadenPlan(extra_title_variants=["Data Analyst II"], broader_location="Karnataka")
        if schema is BatchExtraction:
            ids = re.findall(r"### id: (\S+)", user)
            return BatchExtraction(
                postings=[PostingExtract(id=i, relevant=True, skills=["SQL", "Postgres", "PostgreSQL", "Excel"]) for i in ids]
            )  # fmt: skip
        if schema is BriefDraft:
            if self.bad_brief:
                raise llm.LLMError("boom")
            ev = json.loads(user)["facts"]
            return BriefDraft(
                summary="The market has 9999 postings.",  # ungrounded number on purpose
                insights=[InsightDraft(evidence_id=f["id"], statement=f["text"]) for f in ev[:4]],
                suggested_title="Data Analyst", lead_skills=["SQL", "Nonexistent Skill"],
                outlook="Competitive", outlook_reason="Many employers are hiring.",
            )  # fmt: skip
        raise AssertionError(schema)

    def chat_with_tools(self, messages, tools):
        if not self.tool_calls_made or any(m.type == "tool" for m in messages):
            return AIMessage(content="done")
        plan = json.loads(re.search(r"Search plan: (\{.*\})", messages[1].content).group(1))
        calls = [
            {"name": "search_jobs", "id": f"c{i}", "type": "tool_call",
             "args": {"title": t, "location": plan["location"], "country": "xx",
                      "max_days_old": plan["max_days_old"], "pages": self.pages}}
            for i, t in enumerate(plan["title_variants"])
        ]  # fmt: skip
        return AIMessage(content="", tool_calls=calls)


@pytest.fixture
def world(monkeypatch):
    w = World()
    monkeypatch.setattr(adzuna, "_get", w.get)
    monkeypatch.setattr(llm, "structured", w.structured)
    monkeypatch.setattr(llm, "chat_with_tools", w.chat_with_tools)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "key")
    return w


def test_clear_request_skips_the_pause(world):
    run = Run()
    run.start("Data Analyst, Bangalore")
    assert run.pending is None and run.done
    brief = run.result["brief"]
    assert brief["run_notes"]["questions_asked"] == []
    assert brief["stats"]["n_relevant"] == 120  # 60 per title x 2 variants
    assert brief["run_notes"]["search_retries"] == 0
    # 120 postings / batch size 40 -> 3 parallel batches, all merged
    assert len(run.result["batch_results"]) == 3
    # Postgres and PostgreSQL merge; each skill counted once per posting
    skills = {s["skill"]: s["postings"] for s in brief["stats"]["skills"]}
    assert skills["PostgreSQL"] == 120 and skills["SQL"] == 120 and skills["Excel"] == 120


def test_ambiguous_request_pauses_and_resumes_on_same_thread(world):
    run = Run()
    run.start("Engineer, Texas")
    assert run.pending["type"] == "clarify"
    assert run.pending["questions"] == ["Which kind of engineer?", "Which city in Texas?"]
    assert "brief" not in run.result
    thread = run.thread_id

    run.resume(["software", "Austin, whatever"])
    assert run.thread_id == thread and run.done
    notes = run.result["brief"]["run_notes"]
    assert [q["answer"] for q in notes["questions_asked"]] == ["software", "Austin, whatever"]
    assert "Assumed Austin because the answer was vague." in notes["assumptions"]
    assert run.result["request"]["role"] == "Software Engineer"


def test_too_few_postings_broadens_at_most_twice(world):
    world.n_results = 3  # never enough
    run = Run()
    run.start("Data Analyst, Bangalore")
    brief = run.result["brief"]
    assert brief["run_notes"]["search_retries"] == 2
    assert any("directional" in w for w in brief["run_notes"]["warnings"])
    assert any("Karnataka" in a for a in brief["run_notes"]["assumptions"])
    assert run.result["plan"]["max_days_old"] == 120  # 30 -> 60 -> 120


def test_api_outage_does_not_crash(world):
    world.fail_with = "down"
    run = Run()
    run.start("Data Analyst, Bangalore")
    brief = run.result["brief"]
    assert brief["stats"]["n_relevant"] == 0
    assert brief["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert any("Jobs API" in w for w in brief["run_notes"]["warnings"])


def test_bad_credentials_stop_retrying(world):
    world.fail_with = "auth"
    run = Run()
    run.start("Data Analyst, Bangalore")
    assert run.result["brief"]["run_notes"]["search_retries"] == 0


def test_model_makes_no_tool_calls_falls_back(world):
    world.tool_calls_made = False
    run = Run()
    run.start("Data Analyst, Bangalore")
    assert run.result["brief"]["stats"]["n_relevant"] > 0
    assert any("no tool calls" in w for w in run.result["brief"]["run_notes"]["warnings"])


def test_brief_numbers_are_grounded_and_confidence_comes_from_code(world):
    run = Run()
    run.start("Data Analyst, Bangalore")
    brief = run.result["brief"]
    assert "9999" not in brief["summary"]  # ungrounded summary is replaced
    for ins in brief["insights"]:
        assert ins["confidence"] in {"High", "Medium", "Low"} and ins["postings_behind"] > 0
    assert brief["recommendations"]["top_skills"][0] == "SQL"
    assert "Nonexistent Skill" not in brief["recommendations"]["top_skills"]
    band = brief["recommendations"]["salary_band"]
    assert band["low"] < band["high"] and band["currency"] == "INR"
    assert brief["hiring_outlook"]["rating"] == "Competitive"


def test_brief_writer_failure_falls_back_to_template(world):
    world.bad_brief = True
    run = Run()
    run.start("Data Analyst, Bangalore")
    brief = run.result["brief"]
    assert len(brief["insights"]) >= 3
    assert any("templated" in w for w in brief["run_notes"]["warnings"])
    assert "## Hiring outlook" in run.result["brief_markdown"]


def test_plan_approval_pause_and_edit(world):
    run = Run()
    run.start("Data Analyst, Bangalore", review_plan=True)
    assert run.pending["type"] == "approve_plan"
    assert run.pending["plan"]["country_code"] == "in"  # code, not the model, owns the country
    run.resume({"max_days_old": 14})
    assert run.done and run.result["plan"]["max_days_old"] == 14
    assert any("edited the search plan" in a for a in run.result["brief"]["run_notes"]["assumptions"])


def test_tool_country_is_forced_to_plan_country(world, monkeypatch):
    # the fake model asks for country "xx"; the agent must still query the plan's "in"
    seen = []
    orig = world.get
    world.get = lambda url, params: (seen.append(url), orig(url, params))[1]
    monkeypatch.setattr(adzuna, "_get", world.get)
    Run().start("Data Analyst, Bangalore")
    assert seen and all("/in/search/" in u for u in seen)


def test_vague_answers_that_leave_gaps_ask_again_then_proceed_with_defaults(world, monkeypatch):
    """Two rounds of questions at most; then proceed with documented assumptions."""
    orig = world.structured

    def vague(schema, system, user):
        if schema is AnswersResult:  # the user's answers never give us a location
            return AnswersResult(
                request=HiringRequest(role="Software Engineer", location=None, country_code=None),
                questions=["Which city?"],
            )  # fmt: skip
        return orig(schema, system, user)

    monkeypatch.setattr(llm, "structured", vague)
    run = Run()
    run.start("Engineer, Texas")
    run.resume(["idk", "idk"])
    assert run.pending["type"] == "clarify"  # asked a second time
    run.resume(["anything"])
    assert run.done  # no third round
    notes = run.result["brief"]["run_notes"]
    assert len(notes["questions_asked"]) == 3
    assert any("Location not clarified" in a for a in notes["assumptions"])


def test_vague_answer_with_fields_filled_proceeds_with_assumption(world):
    run = Run()
    run.start("Engineer, Texas")
    run.resume(["whatever", "any"])
    assert run.done and run.pending is None


def test_more_than_200_postings_are_batched_and_merged(world):
    world.n_results = 130  # per title x 2 titles = 260 postings, fetched in 3 pages each
    world.pages = 3
    run = Run()
    run.start("Data Analyst, Bangalore")
    brief = run.result["brief"]
    assert brief["stats"]["n_relevant"] == 260
    assert len(run.result["batch_results"]) == 7  # ceil(260 / 40)
    assert brief["stats"]["n_analysed"] == 260
    skills = {s["skill"]: s["postings"] for s in brief["stats"]["skills"]}
    assert skills["SQL"] == 260  # merged across all batches, counted once per posting
    assert run.result["batch_results"] and not any(b["error"] for b in run.result["batch_results"])


def test_postings_above_the_cap_are_truncated_and_reported(world, monkeypatch):
    monkeypatch.setattr(config, "MAX_POSTINGS", 80)
    world.n_results = 130
    world.pages = 3
    run = Run()
    run.start("Data Analyst, Bangalore")
    assert run.result["brief"]["stats"]["n_relevant"] == 80
    assert any("only the newest 80" in w for w in run.result["brief"]["run_notes"]["warnings"])


def test_failed_batch_is_skipped_and_reported(world, monkeypatch):
    orig = world.structured
    calls = {"n": 0}

    def flaky(schema, system, user):
        if schema is BatchExtraction:
            calls["n"] += 1
            if calls["n"] == 2:
                raise llm.LLMError("rate limited")
        return orig(schema, system, user)

    monkeypatch.setattr(llm, "structured", flaky)
    run = Run()
    run.start("Data Analyst, Bangalore")  # 120 postings -> 3 batches, one fails
    st = run.result["brief"]["stats"]
    assert st["n_analysed"] == 80 and st["n_relevant"] == 120
    assert any("not analysed" in w for w in run.result["brief"]["run_notes"]["warnings"])
