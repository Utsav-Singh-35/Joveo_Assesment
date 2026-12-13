"""Long-term memory: user preferences remembered across runs with a LangGraph Store.

A Store is key-value storage shared by all threads (unlike the checkpointer, which holds the state
of one run). Preferences are kept under the namespace ("users", <user_id>, "preferences").
No user_id means no memory is read or written.
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from . import config

log = logging.getLogger(__name__)
KEY = "profile"


def namespace(user_id: str) -> tuple[str, str, str]:
    return ("users", user_id, "preferences")


def clean_user_id(user_id: str | None) -> str | None:
    """Letters, digits, dash, underscore, dot only (it is a storage key); empty -> no memory."""
    uid = "".join(c for c in (user_id or "").strip().lower() if c.isalnum() or c in "-_.")[:40]
    return uid or None


def default_store() -> BaseStore:
    """SQLite-backed store so memory survives restarts; falls back to in-process memory."""
    try:
        from langgraph.store.sqlite import SqliteStore

        path = config.MEMORY_DB
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        store = SqliteStore(conn)
        store.setup()
        return store
    except Exception as e:  # missing package or unwritable disk: memory still works per process
        log.warning("Persistent memory unavailable (%s); using in-process memory.", e)
        return InMemoryStore()


def load(store: BaseStore | None, user_id: str | None) -> dict:
    uid = clean_user_id(user_id)
    if store is None or uid is None:
        return {}
    item = store.get(namespace(uid), KEY)
    return dict(item.value) if item else {}


def save(store: BaseStore | None, user_id: str | None, prefs: dict) -> None:
    uid = clean_user_id(user_id)
    if store is not None and uid is not None:
        store.put(namespace(uid), KEY, prefs)


def forget(store: BaseStore | None, user_id: str | None) -> None:
    uid = clean_user_id(user_id)
    if store is not None and uid is not None:
        store.delete(namespace(uid), KEY)


def update_preferences(prefs: dict, request: dict) -> dict:
    """New preferences after a finished run. Pure function, so it is easy to test.

    country_code: the market of the most recent run. currency: only if one was stated or
    remembered. The last request is kept so the UI can show what is remembered.
    """
    new = dict(prefs)
    if request.get("country_code"):
        new["country_code"] = request["country_code"]
    if request.get("currency"):
        new["currency"] = str(request["currency"]).upper()
    new["last_role"] = request.get("role")
    new["last_location"] = request.get("location")
    new["runs"] = int(prefs.get("runs", 0)) + 1
    return new
