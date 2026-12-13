"""LLM access: one place for model creation, structured output with retries, and fallback."""

from __future__ import annotations

import logging
import re
import time
import warnings

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from . import config

log = logging.getLogger(__name__)

# Gemini 3.x ignores `temperature`; the warning is noise.
warnings.filterwarnings("ignore", message=".*fixed sampling defaults.*")

# Errors that retrying the same model can never fix: unknown model, bad or missing key.
_PERMANENT = re.compile(
    r"\b(401|403|404)\b|NOT_FOUND|PERMISSION_DENIED|UNAUTHENTICATED|invalid_api_key|"
    r"API key not valid|model_not_found|no longer available",
    re.I,
)


class LLMError(Exception):
    """The model could not produce valid output after all retries and the fallback model."""


def get_model(name: str | None = None):
    return init_chat_model(name or config.LLM_MODEL, temperature=0)


def _models() -> list[str]:
    names = [config.LLM_MODEL]
    if config.FALLBACK_LLM_MODEL and config.FALLBACK_LLM_MODEL != config.LLM_MODEL:
        names.append(config.FALLBACK_LLM_MODEL)
    return names


def _backoff(attempt: int) -> None:
    time.sleep(min(5 * 2**attempt, 40))  # rate limits need real waits


def structured(schema: type[BaseModel], system: str, user: str) -> BaseModel:
    """Call the model and return a validated `schema` instance.

    Per model: up to LLM_ATTEMPTS tries. Malformed output is retried with the error fed back to the
    model; rate limits and timeouts are retried with backoff; permanent errors (unknown model, bad
    key) skip straight to the fallback model. Raises LLMError if every model fails.
    """
    last_error = ""
    for name in _models():
        feedback = ""
        for attempt in range(config.LLM_ATTEMPTS):
            try:
                model = get_model(name).with_structured_output(schema)
                result = model.invoke([SystemMessage(system), HumanMessage(user + feedback)])
                if isinstance(result, dict):
                    result = schema.model_validate(result)
                if not isinstance(result, schema):
                    raise ValueError("model returned no structured output")
                return result
            except (ValidationError, ValueError) as e:  # malformed output: tell the model why
                last_error = f"{type(e).__name__}: {str(e)[:300]}"
                feedback = (
                    f"\n\nYour previous answer was invalid ({last_error}). "
                    "Return output that matches the schema exactly."
                )
            except Exception as e:  # rate limits, timeouts, provider errors
                last_error = f"{type(e).__name__}: {str(e)[:300]}"
                if _PERMANENT.search(str(e)):
                    log.warning("LLM %s failed permanently (%s); trying next model", name, last_error)
                    break
                _backoff(attempt)
            log.warning("LLM %s attempt %d failed: %s", name, attempt + 1, last_error)
    raise LLMError(last_error or "LLM call failed")


def chat_with_tools(messages: list[BaseMessage], tools: list) -> AIMessage:
    """One model turn with tools bound; the model decides which tool calls to make."""
    last_error = ""
    for name in _models():
        for attempt in range(config.LLM_ATTEMPTS):
            try:
                return get_model(name).bind_tools(tools).invoke(messages)
            except Exception as e:
                last_error = f"{type(e).__name__}: {str(e)[:300]}"
                log.warning("LLM %s tool call attempt %d failed: %s", name, attempt + 1, last_error)
                if _PERMANENT.search(str(e)):
                    break
                _backoff(attempt)
    raise LLMError(last_error or "LLM tool call failed")
