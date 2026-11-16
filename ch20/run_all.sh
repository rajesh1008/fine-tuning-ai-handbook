#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch20${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
{
  for f in $(cat ch20/ORDER); do echo "######## ch20/$f"; ${PY:-python3} ch20/$f; done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|Loading weights|torch_dtype|Building labels|Truncating train|Dropping fully|^\{'loss'|^\{'train_runtime'|Some weights of|The new embeddings|we found it was also used|huggingface/tokenizers|UserWarning" | tee ch20/OUTPUT.txt
