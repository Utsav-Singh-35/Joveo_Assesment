import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from talent_scout import adzuna, config, llm  # noqa: E402


@pytest.fixture(autouse=True)
def no_sleeping(monkeypatch):
    """Retries and backoff must not slow the test suite down."""
    monkeypatch.setattr(adzuna, "_sleep", lambda s: None)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "ADZUNA_CACHE", False)  # tests must never touch disk or quota
