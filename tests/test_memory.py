"""Long-term memory (LangGraph Store): preferences survive across runs and threads."""

import sqlite3

from langgraph.store.memory import InMemoryStore

from talent_scout import llm, memory
from talent_scout.graph import build_graph
from talent_scout.runner import Run
from talent_scout.schemas import HiringRequest, IntakeResult
from test_graph import World, world  # noqa: F401  (fixture: fake LLM + fake jobs API)


def test_update_preferences_is_pure_and_counts_runs():
    prefs = memory.update_preferences({}, {"role": "Data Analyst", "location": "Pune", "country_code": "in"})
    assert prefs == {"country_code": "in", "last_role": "Data Analyst", "last_location": "Pune", "runs": 1}
    again = memory.update_preferences(prefs, {"role": "X", "location": "Y", "country_code": "us", "currency": "usd"})
    assert again["runs"] == 2 and again["currency"] == "USD" and again["country_code"] == "us"
    assert prefs["runs"] == 1  # input untouched


def test_user_id_is_sanitised_and_empty_means_no_memory():
    assert memory.clean_user_id("  Utsav Singh! ") == "utsavsingh"
    assert memory.clean_user_id("../../etc") == "....etc"  # nothing path-like survives as a separator
    assert memory.clean_user_id("") is None and memory.clean_user_id(None) is None
    store = InMemoryStore()
    memory.save(store, "", {"a": 1})  # no user: silently ignored
    assert memory.load(store, "") == {} and list(store.search(("users",))) == []


def test_sqlite_store_persists_across_connections(tmp_path):
    from langgraph.store.sqlite import SqliteStore

    path = str(tmp_path / "mem.sqlite")

    def open_store():
        s = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
        s.setup()
        return s

    memory.save(open_store(), "ana", {"country_code": "in"})
    assert memory.load(open_store(), "ana") == {"country_code": "in"}  # a brand-new connection
    assert memory.load(open_store(), "bob") == {}  # users are isolated
    memory.forget(open_store(), "ana")
    assert memory.load(open_store(), "ana") == {}


def test_a_finished_run_saves_preferences_for_the_next_run(world):
    store = InMemoryStore()
    graph = build_graph(store=store)
    run = Run(graph=graph, user_id="ana")
    run.start("Data Analyst, Bangalore")
    assert run.done
    saved = memory.load(store, "ana")
    assert saved["country_code"] == "in" and saved["last_location"] == "Bangalore" and saved["runs"] == 1
    # a second, separate run (new thread) sees it and increments
    Run(graph=graph, user_id="ana").start("Data Analyst, Bangalore")
    assert memory.load(store, "ana")["runs"] == 2


def test_run_without_user_reads_and_writes_nothing(world):
    store = InMemoryStore()
    Run(graph=build_graph(store=store), user_id=None).start("Data Analyst, Bangalore")
    assert list(store.search(("users",))) == []


def test_remembered_country_resolves_an_ambiguous_city_without_asking(world, monkeypatch):
    """"Hyderabad" has no country in the request. With memory the agent assumes India and does not pause."""
    orig = world.structured

    def structured(schema, system, user):
        if schema is IntakeResult and "Hyderabad" in user:
            # the model could not tell the country, so it gives no country and no questions
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Hyderabad", country_code=None),
                is_clear=True,
            )
        return orig(schema, system, user)

    monkeypatch.setattr(llm, "structured", structured)
    store = InMemoryStore()
    memory.save(store, "ana", {"country_code": "in", "runs": 3})
    run = Run(graph=build_graph(store=store), user_id="ana")
    run.start("Data Analyst, Hyderabad")
    assert run.pending is None and run.done  # no question asked
    assert run.result["plan"]["country_code"] == "in"
    notes = run.result["brief"]["run_notes"]["assumptions"]
    assert any("remembered country 'in'" in a for a in notes)

    # without memory, the same request must ask
    cold = Run(graph=build_graph(store=InMemoryStore()), user_id="newbie")
    cold.start("Data Analyst, Hyderabad")
    assert cold.pending and cold.pending["type"] == "clarify"


def test_stated_currency_is_remembered_and_applied_next_time(world, monkeypatch):
    orig = world.structured

    def structured(schema, system, user):
        if schema is IntakeResult:
            cur = "USD" if "in USD" in user else None
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", currency=cur),
                is_clear=True,
            )
        return orig(schema, system, user)

    monkeypatch.setattr(llm, "structured", structured)
    store = InMemoryStore()
    graph = build_graph(store=store)
    Run(graph=graph, user_id="ana").start("Data Analyst, Bangalore in USD")
    assert memory.load(store, "ana")["currency"] == "USD"

    second = Run(graph=graph, user_id="ana")
    second.start("Data Analyst, Bangalore")  # no currency stated this time
    assumptions = second.result["brief"]["run_notes"]["assumptions"]
    assert any("remembered currency preference USD" in a for a in assumptions)
    assert any("USD not applied" in a for a in assumptions)  # and we are honest that there is no FX


def test_memory_never_overrides_what_the_user_stated(world):
    store = InMemoryStore()
    memory.save(store, "ana", {"country_code": "us"})
    run = Run(graph=build_graph(store=store), user_id="ana")
    run.start("Data Analyst, Bangalore")  # the model resolves India itself
    assert run.result["plan"]["country_code"] == "in"
    assert memory.load(store, "ana")["country_code"] == "in"  # and memory follows the latest market


def test_memory_does_not_override_a_stated_unsupported_country(world, monkeypatch):
    """"Karachi, Pakistan" names a country Adzuna does not support. Memory ('in') must not take over."""
    orig = world.structured

    def structured(schema, system, user):
        if schema is IntakeResult:
            return IntakeResult(
                request=HiringRequest(role="Data Analyst", location="Karachi", country_name="Pakistan", country_code=None),
                is_clear=True,
            )
        return orig(schema, system, user)

    monkeypatch.setattr(llm, "structured", structured)
    store = InMemoryStore()
    memory.save(store, "ana", {"country_code": "in"})
    run = Run(graph=build_graph(store=store), user_id="ana")
    run.start("Data Analyst, Karachi, Pakistan")
    assert run.pending and run.pending["type"] == "clarify"  # asks which supported country to use
    assert run.pending["questions"] and "supported" in run.pending["questions"][0]
