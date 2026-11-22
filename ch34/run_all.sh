#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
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
# ch34 must precede ch32 so `import common` resolves to this chapter.
export PYTHONPATH="$PWD:$PWD/ch34:$PWD/ch32${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
{
  for f in $(cat ch34/ORDER); do
    echo "######## ch34/$f"
    if [ "$f" = report.py ]; then
      flock /tmp/book2-score.lock ${PY} ch34/$f
    else
      ${PY} ch34/$f
    fi
  done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning" | tee ch34/OUTPUT.txt
