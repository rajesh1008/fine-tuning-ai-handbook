#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch53${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
{
  for f in $(cat ch53/ORDER); do echo "######## ch53/$f"; ${PY:-python3} ch53/$f; done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning|huggingface/tokenizers" | tee ch53/OUTPUT.txt
