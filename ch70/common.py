"""Shared paths for Chapter 70."""
from __future__ import annotations
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results.json"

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
