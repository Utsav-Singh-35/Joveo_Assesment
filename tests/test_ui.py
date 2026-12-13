"""Drive the Streamlit app headlessly (fake LLM and jobs API) to check both pauses and the gate."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from talent_scout import config
from test_graph import world  # noqa: F401  (fixture: fake LLM + fake jobs API)

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "LLM_MODEL", "google_genai:fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    return AppTest.from_file(APP, default_timeout=60).run()


def submit(at, text, review=False):
    at.main.text_input[0].set_value(text)
    if review:
        at.checkbox[0].check()
    at.main.button[0].click().run()
    return at


def test_clear_request_shows_the_brief_without_a_pause(app):
    at = submit(app, "Data Analyst, Bangalore")
    assert not at.exception and not at.error
    assert "Talent Market Brief" in at.markdown[0].value
    assert [b.label for b in at.get("download_button")] == ["Download JSON", "Download Markdown"]


def test_clarifying_pause_form_then_resume(app):
    at = submit(app, "Engineer, Texas")
    assert [s.value for s in at.main.subheader] == ["A few questions first"]
    assert len(at.main.text_input) == 2  # one box per question
    for box in at.main.text_input:
        box.set_value("software / Austin")
    at.main.button[0].click().run()
    assert not at.exception and not at.error
    assert "Software Engineer, Austin" in at.markdown[0].value


def test_plan_approval_pause_approve_unchanged(app):
    at = submit(app, "Data Analyst, Bangalore", review=True)
    assert [s.value for s in at.main.subheader] == ["Review the search plan"]
    assert '"country_code": "in"' in at.text_area[0].value
    at.main.button[0].click().run()  # approve as is
    assert not at.exception and not at.error
    assert "Talent Market Brief" in at.markdown[0].value


def test_plan_approval_pause_edit_the_plan(app):
    at = submit(app, "Data Analyst, Bangalore", review=True)
    at.text_area[0].set_value(at.text_area[0].value.replace('"max_days_old": 30', '"max_days_old": 14'))
    at.main.button[0].click().run()
    assert not at.exception and not at.error
    md = at.markdown[0].value
    assert "relevant postings in the last 14 days" in md and "last 30 days" not in md  # edit applied


def test_plan_approval_rejects_invalid_json(app):
    at = submit(app, "Data Analyst, Bangalore", review=True)
    at.text_area[0].set_value("{not json")
    at.main.button[0].click().run()
    assert any("not valid JSON" in e.value for e in at.error)
    assert [s.value for s in at.main.subheader] == ["Review the search plan"]  # still paused


def test_access_code_gate(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "LLM_MODEL", "google_genai:fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("APP_PASSWORD", "letmein")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert len(at.text_input) == 1 and not at.checkbox  # only the access code box
    at.text_input[0].set_value("wrong").run()
    assert any("Wrong access code" in e.value for e in at.error)
    at.text_input[0].set_value("letmein").run()
    assert len(at.checkbox) == 1  # the real form is now visible


def test_missing_credentials_show_setup_message(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "")
    monkeypatch.setattr(config, "LLM_MODEL", "google_genai:fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert any("Setup needed" in e.value and "ADZUNA" in e.value for e in at.error)


def test_memory_sidebar_remembers_and_forgets(app):
    app.sidebar.text_input[0].set_value("Ana").run()
    assert any("Nothing remembered" in m.value for m in app.sidebar.markdown)
    submit(app, "Data Analyst, Bangalore")
    assert "Talent Market Brief" in app.main.markdown[0].value
    app.run()  # a fresh script run, as after any interaction
    assert app.sidebar.json, "remembered preferences should now be listed"
    assert '"country_code": "in"' in app.sidebar.json[0].value.replace("'", '"')
    app.sidebar.button[0].click().run()  # Forget me
    assert any("Nothing remembered" in m.value for m in app.sidebar.markdown)


def test_no_name_means_no_memory(app):
    submit(app, "Data Analyst, Bangalore")
    assert not app.sidebar.json