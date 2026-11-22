"""Shared paths for the Chapter 69 economics lab."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results.json"
# Official prior-chapter token counts (usd was null in those chapters).
CH65_PROMPT, CH65_COMPLETION, CH65_CALLS = 2727, 12, None  # from ch65 official hosted
# ch65: 2,727 prompt / 12 completion — confirm later if needed
CH66_PROMPT, CH66_COMPLETION, CH66_CALLS = 2946, 600, 12


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_results(data):
    RESULTS.write_text(json.dumps(data, indent=2))
    return RESULTS


def save_result(key, value):
    d = load_results()
    d[key] = value
    save_results(d)
    return value
