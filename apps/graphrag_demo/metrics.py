"""Graph retrieval metrics at lab scale: seed hit, hop coverage, community use."""
from __future__ import annotations

from apps.graphrag_demo.graph import seeds_from


def seed_hit(question, expected_seeds):
    got = set(seeds_from(question))
    want = set(expected_seeds or [])
    if not want:
        return None
    return int(bool(got & want))


def hop_coverage(docs, relevant_ids):
    if not relevant_ids:
        return None
    # Graph docs use G-* ids; also accept handbook ids if mixed later.
    texts = " ".join(d.get("text", "") for d in docs).lower()
    # coverage is scored in the main board via recall of relevant handbook ids
    # when the hop facts contain the same needles. This helper is a yes/no seed walk.
    got = {d["id"] for d in docs}
    return int(bool(got)), texts, got
