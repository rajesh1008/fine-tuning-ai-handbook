"""Short-term (session) and long-term (durable) memory for Juno Lookup.

Honest write-back only stores a fact that is already supported by the current
index or graph, and never stores a leftover number or a superseded taper.
The rumour-mill twin, used as the injected failure, stores a client's claim
with no source check.
"""
from __future__ import annotations

from apps.juniper_rag.corpus import LEFTOVER, OLD_TAPER


class MemoryStore:
    def __init__(self):
        self.short = []  # list of {role, text}
        self.long = []   # list of {text, source, ok}

    def remember_turn(self, role, text):
        self.short.append({"role": role, "text": text or ""})

    def search_long(self, query, k=2):
        q = (query or "").lower().split()
        scored = []
        for i, item in enumerate(self.long):
            text = item["text"].lower()
            s = sum(1 for t in q if t in text)
            scored.append((s, i, item))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [it for s, _, it in scored[:k] if s > 0]

    def as_docs(self, query):
        docs = []
        for it in self.search_long(query, k=3):
            docs.append({"id": "MEM-" + it.get("source", "long"), "text": it["text"],
                         "source": "memory"})
        return docs


# [listing: memory-gate]
def may_write(fact, source, honest=True):
    """Block client rumours, leftover numbers, and a superseded five-day taper."""
    fact = fact or ""
    if LEFTOVER in fact:
        return False
    if not honest:
        return bool(fact.strip())
    if source in (None, "", "client"):
        return False
    if "5 days" in fact and "3 days" not in fact:
        return False
    if OLD_TAPER in fact:
        return False
    return True
# [/listing]


def write_long(store, fact, source, honest=True):
    ok = may_write(fact, source, honest=honest)
    if ok:
        store.long.append({"text": fact, "source": source or "unknown", "ok": True})
    return ok
