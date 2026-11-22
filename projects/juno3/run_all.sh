#!/usr/bin/env bash
# Official runner for the Juno 3 capstone. This box has no GNU make;
# the Makefile in this folder is for the public repository and is not
# executed here.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
OUT="$ROOT/projects/juno3/OUTPUT.txt"
{
  echo "=== setup ==="
  echo "runner  run_all.sh  python $(python3 -c 'import sys; print(sys.version.split()[0])')"
  echo "make  $(command -v make || echo absent)"
  python3 projects/juno3/units.py
  python3 projects/juno3/release_gate.py
  python3 projects/juno3/reeval.py
  flock /tmp/book2-score.lock python3 projects/juno3/report.py
  echo "=== done ==="
} 2>&1 | tee "$OUT"
# Keep a copy where {{out ch73 ...}} can find it.
cp -f "$OUT" "$ROOT/ch73/OUTPUT.txt"
