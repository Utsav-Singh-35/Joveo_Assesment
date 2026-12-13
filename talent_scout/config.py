"""Central configuration. Everything tunable lives here, read from the environment / .env."""

import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- LLM -------------------------------------------------------------------
# "<provider>:<model>", resolved by langchain's init_chat_model.
# Examples: openai:gpt-4o-mini, anthropic:claude-sonnet-4-5, google_genai:gemini-3.5-flash-lite
LLM_MODEL = os.getenv("LLM_MODEL", "google_genai:gemini-3.5-flash-lite")
# Optional second model used when the primary keeps returning malformed output.
FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "")
LLM_ATTEMPTS = _int("LLM_ATTEMPTS", 4)  # attempts per model before giving up

# --- Jobs API (Adzuna) -----------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
HTTP_TIMEOUT = _int("HTTP_TIMEOUT", 15)  # seconds
HTTP_RETRIES = _int("HTTP_RETRIES", 3)  # retries on 429 / 5xx / timeouts
HTTP_BACKOFF = float(os.getenv("HTTP_BACKOFF", "1.5"))  # base seconds, doubles per retry
RESULTS_PER_PAGE = 50  # Adzuna maximum
# Cache API responses on disk so repeat runs cost no quota (free Adzuna keys start with 25 calls).
ADZUNA_CACHE = os.getenv("ADZUNA_CACHE", "1") == "1"
CACHE_DIR = os.getenv("CACHE_DIR", ".cache/adzuna")
CACHE_TTL_HOURS = _int("CACHE_TTL_HOURS", 24)

# --- Long-term memory ----------------------------------------------------------------
MEMORY_DB = os.getenv("MEMORY_DB", ".cache/memory.sqlite")  # SQLite file for the LangGraph Store

# --- Agent behaviour ---------------------------------------------------------
MIN_POSTINGS = _int("MIN_POSTINGS", 20)  # fewer relevant postings than this -> broaden
MAX_BROADEN_RETRIES = 2  # spec: at most two retries
MAX_POSTINGS = _int("MAX_POSTINGS", 400)  # hard cap on postings analysed (cost control)
BATCH_SIZE = _int("BATCH_SIZE", 40)  # postings per LLM analysis call
MAX_PARALLEL_BATCHES = _int("MAX_PARALLEL_BATCHES", 2)  # keeps us under LLM rate limits
DESCRIPTION_CHARS = 1200  # description text sent to the LLM per posting
MAX_TOOL_ROUNDS = 2  # model <-> tool round trips per fetch step
MAX_TOOL_CALLS = 4  # tool calls per fetch step (each page fetched costs Adzuna quota)

# --- Confidence thresholds (justified in README) -----------------------------
CONF_HIGH_MIN = 30  # >= this many postings behind a claim -> High
CONF_MEDIUM_MIN = 10  # >= this -> Medium, below -> Low
SALARY_MIN_DISCLOSURE = 0.25  # below this share of postings with pay -> downgrade one level
SALARY_MAX_SPREAD = 2.0  # p75/p25 above this -> salary claim cannot be High
