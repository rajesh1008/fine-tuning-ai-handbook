"""Shared paths for the Chapter 65 evaluation-programme lab."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CACHE = HERE / "cache_grok.json"
COST = HERE / "hosted_cost.json"
SEED = 65
FLAG = 0.60
N_SAMPLES = 8  # official k-budget for pass@k and pass@(k,T)


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_results(data):
    RESULTS.write_text(json.dumps(data, indent=2))
    return RESULTS
