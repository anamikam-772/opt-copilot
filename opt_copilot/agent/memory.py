"""Memory across sessions: each student's confirmed timeline, pending confirmations and
recent conversation, keyed by an anonymous id the browser keeps.

Firestore on Cloud Run; an in-process dict when Firestore isn't available (local runs,
tests), so the app still works and /api/diag says which one is active.
"""

import logging
import os
from copy import deepcopy

log = logging.getLogger("opt_copilot.memory")
HISTORY_KEEP = 20


def empty_user() -> dict:
    return {"timeline": {"authorizations": [], "employments": [], "address_changes": []},
            "pending": {}, "history": []}


class DictStore:
    kind = "in-memory"

    def __init__(self):
        self._d: dict[str, dict] = {}

    def load(self, uid: str) -> dict:
        return deepcopy(self._d.get(uid) or empty_user())

    def save(self, uid: str, doc: dict) -> None:
        doc["history"] = doc.get("history", [])[-HISTORY_KEEP:]
        self._d[uid] = deepcopy(doc)

    def delete(self, uid: str) -> None:
        self._d.pop(uid, None)


class FirestoreStore:
    kind = "firestore"

    def __init__(self, collection: str = "opt_copilot_users"):
        from google.cloud import firestore

        from ..llm import vertex_project
        self._col = firestore.Client(project=vertex_project()).collection(collection)
        self._col.document("_healthcheck").set({"ok": True})  # fail fast if not usable

    def load(self, uid: str) -> dict:
        snap = self._col.document(uid).get()
        doc = snap.to_dict() if snap.exists else None
        base = empty_user()
        if doc:
            base.update(doc)
        return base

    def save(self, uid: str, doc: dict) -> None:
        doc["history"] = doc.get("history", [])[-HISTORY_KEEP:]
        self._col.document(uid).set(doc)

    def delete(self, uid: str) -> None:
        self._col.document(uid).delete()


def make_store():
    if os.environ.get("MEMORY", "auto") != "memory":
        try:
            return FirestoreStore(), None
        except Exception as e:  # noqa: BLE001
            log.warning("Firestore unavailable, using in-memory store: %s", e)
            return DictStore(), f"{type(e).__name__}: {str(e)[:200]}"
    return DictStore(), None
