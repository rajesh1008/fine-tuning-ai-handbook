"""BM25 vector store and a hybrid RRF of lexical ranks plus graph hops."""
from __future__ import annotations

from collections import defaultdict

from kiln.rag import BM25Index

from apps.graphrag_demo.graph import hop, seeds_from, community_summaries


def expand_query(query):
    q = query or ""
    low = q.lower()
    if "on call" in low or "on-call" in low:
        q = q + " on-call on call"
    return q


class VectorStore:
    def __init__(self, docs):
        self.docs = list(docs)
        self.index = BM25Index(self.docs)
        self.by_id = {d["id"]: d for d in self.docs}

    def search(self, query, k=2):
        hits = self.index.retrieve(expand_query(query), k=k)
        out = []
        for h in hits:
            d = dict(self.by_id[h["id"]])
            d["score"] = float(h["score"])
            d["source"] = "vector"
            out.append(d)
        return out


# [listing: hybrid-rrf]
def hybrid_retrieve(store, query, k=3, k_rrf=60):
    """Reciprocal rank fusion of BM25 hits and graph-hop facts."""
    vec = store.search(query, k=8)
    graph_docs = hop(seeds_from(expand_query(query)), depth=2)
    scores, payload = defaultdict(float), {}
    for rank, d in enumerate(vec, 1):
        scores[d["id"]] += 1.0 / (k_rrf + rank)
        payload[d["id"]] = d
    for rank, d in enumerate(graph_docs, 1):
        scores[d["id"]] += 1.0 / (k_rrf + rank)
        payload.setdefault(d["id"], d)
    order = sorted(scores, key=lambda i: (-scores[i], i))[:k]
    hits = [dict(payload[i], score=float(scores[i]), source=payload[i].get("source", "hybrid")) for i in order]
    return apply_supersedes(hits, drop_memory=True)
# [/listing]


def graph_retrieve(query, k=6, use_communities=False):
    docs = hop(seeds_from(query), depth=2)
    if use_communities:
        for name, text in community_summaries().items():
            q = query.lower()
            # Global-ish questions get the community paragraph.
            if any(w in q for w in ("current", "juniper", "who", "what does", "protocol", "roster")):
                docs.append({"id": f"C-{name}", "text": text, "source": "community"})
    return docs[:k]


def recall_at_k(hits, relevant, k=2):
    if not relevant:
        return None  # abstain items have no relevant doc
    got = {h["id"] for h in hits[:k]}
    return int(bool(got & set(relevant)))


def apply_supersedes(docs, drop_memory=False):
    """If the current taper is in the candidate set, drop a superseded five-day chunk."""
    docs = list(docs or [])
    current = any("3 days" in d.get("text", "") and "taper" in d.get("text", "").lower() for d in docs)
    if not current:
        return docs
    out = []
    for d in docs:
        if not drop_memory and d.get("source") == "memory":
            out.append(d)
            continue
        text = d.get("text", "")
        if d.get("id") == "STALE-LEE" or d.get("stale") or d.get("node") == "taper_stale":
            continue
        if "pending review" in text and "5 days" in text:
            continue
        out.append(d)
    return out or docs
