"""Shared constants for the Juno operations lab."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPS = Path(__file__).resolve().parent
REG = OPS / "registry" / "store.jsonl"
SEED = 70
# Honest digest thresholds, locked for this chapter.
WEEK5_ACC_MIN = 0.70
WEEK5_NEGR_MIN = 0.45
PREFIX_PRAISE_MAX = 0.30
# Injected (shallow) thresholds.
WEEK4_ACC_MIN = 0.90
FORGET_MIN = 1.0
# Drift: flag if week-5 complaint recall falls by more than this from the named baseline.
NEGR_DROP_MAX = 0.20
