"""Shared paths and result helpers for the Chapter 64 Juno Digest lab."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CACHE = HERE / "cache_grok.json"
COST = HERE / "hosted_cost.json"

SEED = 64
FLAG_THRESHOLD = 0.60
# Official hosted board sizes. Kept compact so the chapter stays inside the spend cap.
HOSTED_REVIEW_N = 12
HOSTED_SOCIAL_N = 6


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {}


def save_results(data):
    RESULTS.write_text(json.dumps(data, indent=2))
    return RESULTS


def pick_stratified(rows, n, seed=SEED):
    """Take the first n/3 of each label in corpus order, then pad if a class is short."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["label"]].append(r)
    per = max(1, n // 3)
    out = []
    for lab in ("neg", "mixed", "pos"):
        out.extend(buckets[lab][:per])
    return out[:n]
