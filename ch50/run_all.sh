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
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch50${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
{
  for f in $(cat ch50/ORDER); do echo "######## ch50/$f"; ${PY:-python3} ch50/$f; done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|UserWarning" | tee ch50/OUTPUT.txt
