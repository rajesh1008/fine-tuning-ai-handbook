#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
# Load the hosted-model key if the reader (or this box) has one. The file is not
# committed, and this script never prints it.
if [ -f /home/box/.secrets/xai.env ]; then
  set -a
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
  set +a
fi
if [ -z "${PY:-}" ]; then
  if [ -x "$PWD/.venv/bin/python" ]; then
    PY="$PWD/.venv/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi
export PY
export PYTHONPATH="$PWD:$PWD/ch30${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
{
  for f in $(cat ch30/ORDER); do
    echo "######## ch30/$f"
    if [ "$f" = report.py ]; then
      flock /tmp/book2-score.lock ${PY:-python3} ch30/$f
    else
      ${PY:-python3} ch30/$f
    fi
  done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning" | tee ch30/OUTPUT.txt
