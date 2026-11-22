#!/usr/bin/env bash
# Official Chapter 67 lab. Never prints the xAI key; this chapter is local-only.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="$ROOT"
OUT="${ROOT}/ch67/OUTPUT.txt"
{
  "$PY" ch67/bias_audit.py
  "$PY" ch67/unlearn_demo.py
  "$PY" ch67/try_its.py
  "$PY" ch67/report.py
} 2>&1 | tee "$OUT"
