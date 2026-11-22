#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="$ROOT"
OUT="${ROOT}/ch70/OUTPUT.txt"
{
  "$PY" ch70/run_ops.py
  "$PY" ch70/try_its.py
  "$PY" ch70/report.py
} 2>&1 | tee "$OUT"
