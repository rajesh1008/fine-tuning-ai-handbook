"""Shared paths for the Chapter 68 compliance lab."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PACK = HERE / "compliance_pack"
RESULTS = HERE / "results.json"
LEFTOVER = "0113-555-0142"
SEED = 68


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
