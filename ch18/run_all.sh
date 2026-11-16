#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch18${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
{
  for f in $(cat ch18/ORDER); do echo "######## ch18/$f"; ${PY:-python3} ch18/$f; done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|Loading weights|torch_dtype|Building labels|Truncating train|Dropping fully|^\{'loss'|^\{'train_runtime'|Some weights of|The new embeddings|we found it was also used|huggingface/tokenizers" | tee ch18/OUTPUT.txt
