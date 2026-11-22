"""Shared paths and result helpers for the Chapter 63 Juno Lookup lab."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CACHE = HERE / "cache_grok.json"
COST = HERE / "hosted_cost.json"

# Keep k small so the extractive reader is not drowned in stale neighbours.
K = 5
SEED = 63


def load_results():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text())
    return {}


def save_results(data):
    RESULTS.write_text(json.dumps(data, indent=2))
    return RESULTS
