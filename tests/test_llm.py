"""LLM retry / fallback behaviour with fake models (no network)."""

import pytest
from pydantic import BaseModel

from talent_scout import config, llm


class Out(BaseModel):
    x: int


class FakeModel:
    """Plays a script: each item is an exception to raise or a value to return."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def models(monkeypatch):
    """models['name'] = FakeModel(...) registers a model under that name."""
    registry = {}
    monkeypatch.setattr(llm, "get_model", lambda name=None: registry[name or config.LLM_MODEL])
    monkeypatch.setattr(config, "LLM_MODEL", "primary")
    monkeypatch.setattr(config, "FALLBACK_LLM_MODEL", "")
    monkeypatch.setattr(config, "LLM_ATTEMPTS", 3)
    return registry


def test_malformed_output_is_retried_with_feedback(models):
    seen = []

    class Spy(FakeModel):
        def invoke(self, messages):
            seen.append(messages[-1].content)
            return super().invoke(messages)

    models["primary"] = Spy([{"x": "not an int"}, Out(x=7)])
    assert llm.structured(Out, "s", "u").x == 7
    assert "previous answer was invalid" in seen[1]


def test_rate_limit_is_retried_then_succeeds(models):
    models["primary"] = FakeModel([RuntimeError("429 RESOURCE_EXHAUSTED"), Out(x=1)])
    assert llm.structured(Out, "s", "u").x == 1
    assert models["primary"].calls == 2


def test_permanent_error_skips_retries_and_uses_fallback(models, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_MODEL", "backup")
    models["primary"] = FakeModel([RuntimeError("404 NOT_FOUND: model is no longer available")])
    models["backup"] = FakeModel([Out(x=3)])
    assert llm.structured(Out, "s", "u").x == 3
    assert models["primary"].calls == 1  # did not waste attempts on a dead model


def test_fallback_used_when_primary_keeps_returning_garbage(models, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_MODEL", "backup")
    models["primary"] = FakeModel([{"bad": 1}] * 3)
    models["backup"] = FakeModel([Out(x=9)])
    assert llm.structured(Out, "s", "u").x == 9
    assert models["primary"].calls == 3


def test_raises_llmerror_when_everything_fails(models, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_MODEL", "backup")
    models["primary"] = FakeModel([RuntimeError("401 bad key")])
    models["backup"] = FakeModel([RuntimeError("timeout")] * 3)
    with pytest.raises(llm.LLMError):
        llm.structured(Out, "s", "u")


def test_tool_chat_falls_back_on_permanent_error(models, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_LLM_MODEL", "backup")
    models["primary"] = FakeModel([RuntimeError("403 PERMISSION_DENIED")])
    models["backup"] = FakeModel(["reply"])
    assert llm.chat_with_tools([], []) == "reply"
