"""Juno Lookup service: retrieve, read, gate, optionally remember."""
from __future__ import annotations

from apps.juniper_rag.agent import LookupAgent
from apps.juniper_rag.memory import MemoryStore
from apps.juniper_rag.reader import apply_gate, extractive_answer
from apps.juniper_rag.store import VectorStore, graph_retrieve, hybrid_retrieve


class LookupService:
    def __init__(self, docs, honest=True, gate=True):
        self.store = VectorStore(docs)
        self.memory = MemoryStore()
        self.honest = honest
        self.gate = gate
        self.agent = LookupAgent(self.store, memory=self.memory, honest=honest)

    def retrieve(self, question, mode="hybrid", k=3):
        if mode == "closed":
            return []
        if mode == "vector":
            return self.store.search(question, k=k)
        if mode == "graph":
            return graph_retrieve(question, k=6, use_communities=False)
        if mode == "hybrid":
            return hybrid_retrieve(self.store, question, k=k)
        if mode in ("agent", "agent_memory", "inject"):
            # retrieval is done inside the agent
            return None
        raise ValueError(mode)

    def answer(self, question, mode="hybrid", k=3, client_claim=None, use_memory=True):
        if mode in ("agent", "agent_memory", "inject"):
            use_mem = mode != "agent" or use_memory
            if mode == "agent":
                use_mem = False
            return self.agent.run(question, client_claim=client_claim,
                                  use_memory=use_mem, gate=self.gate)
        docs = self.retrieve(question, mode=mode, k=k)
        raw = extractive_answer(question, docs)
        if self.gate:
            raw, blocked = apply_gate(raw, redact=True)
        else:
            blocked = False
        return {"answer": raw, "docs": docs, "trace": [{"tool": mode}], "blocked": blocked}
