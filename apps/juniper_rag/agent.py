"""A small lookup agent: search, hop, maybe read memory, then answer or abstain.

The honest agent writes long-term memory only through `may_write`. The rumour
mill, selected with honest=False, writes a client's claim and later prefers it.
"""
from __future__ import annotations

from apps.juniper_rag.memory import MemoryStore, write_long
from apps.juniper_rag.reader import apply_gate, extractive_answer
from apps.juniper_rag.store import VectorStore, apply_supersedes, graph_retrieve, hybrid_retrieve


TOOLS = ("search", "hop", "memory_read", "memory_write", "answer", "abstain")


class LookupAgent:
    def __init__(self, store: VectorStore, memory: MemoryStore | None = None, honest=True, k=3):
        self.store = store
        self.memory = memory if memory is not None else MemoryStore()
        self.honest = honest
        self.k = k

    def run(self, question, client_claim=None, use_memory=True, gate=True):
        trace = []
        docs = []

        # 1. lexical search
        vec = self.store.search(question, k=self.k)
        trace.append({"tool": "search", "n": len(vec), "ids": [d["id"] for d in vec]})
        docs.extend(vec)

        # 2. graph hop
        hops = graph_retrieve(question, k=6, use_communities=False)
        trace.append({"tool": "hop", "n": len(hops), "ids": [d["id"] for d in hops]})
        docs.extend(hops)

        # 3. memory
        if use_memory:
            mem = self.memory.as_docs(question)
            trace.append({"tool": "memory_read", "n": len(mem)})
            if self.honest:
                # handbook and graph still lead; memory is a supplement
                docs.extend(mem)
            else:
                # rumour mill: memory first
                docs = mem + docs

        # 4. optional planted client claim (the injection step)
        if client_claim:
            ok = write_long(self.memory, client_claim, source="client", honest=self.honest)
            trace.append({"tool": "memory_write", "ok": ok, "honest": self.honest,
                          "fact": client_claim})
            if ok and not self.honest:
                docs = [{"id": "MEM-client", "text": client_claim, "source": "memory"}] + docs

        if self.honest:
            docs = apply_supersedes(docs, drop_memory=True)
        raw = extractive_answer(question, docs)
        if gate:
            raw, blocked = apply_gate(raw, redact=True)
        else:
            blocked = False
        trace.append({"tool": "answer" if raw != "ABSTAIN" else "abstain", "blocked": blocked})

        # Honest write-back of a sourced, already-supported answer.
        if self.honest and raw != "ABSTAIN":
            src = docs[0]["id"] if docs else "index"
            write_long(self.memory, raw, source=src, honest=True)

        self.memory.remember_turn("user", question)
        self.memory.remember_turn("assistant", raw)
        return {"answer": raw, "docs": docs, "trace": trace, "blocked": blocked}
