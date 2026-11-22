#!/usr/bin/env bash
# Official Chapter 69 lab. Local only. Never prints API keys.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="$ROOT"
OUT="${ROOT}/ch69/OUTPUT.txt"
{
  "$PY" ch69/run_tco.py
  "$PY" ch69/try_its.py
  "$PY" ch69/report.py
} 2>&1 | tee "$OUT"
