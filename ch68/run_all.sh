#!/usr/bin/env bash
# Official Chapter 68 lab. Local only. Never prints API keys.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="$ROOT"
OUT="${ROOT}/ch68/OUTPUT.txt"
{
  "$PY" ch68/check_pack.py
  "$PY" ch68/pii_weights.py
  "$PY" ch68/dp_fed.py
  "$PY" ch68/try_its.py
  "$PY" ch68/report.py
} 2>&1 | tee "$OUT"
