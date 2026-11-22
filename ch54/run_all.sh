#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch54${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
{
  for f in $(cat ch54/ORDER); do
    echo "######## ch54/$f"
    ${PY:-python3} ch54/$f
    if [ "$f" = "gguf_convert.py" ]; then
      if command -v llama-quantize >/dev/null 2>&1; then
        echo "== llama-quantize found, not invoked: the teaching model is not a llama.cpp GGUF =="
      else
        echo "== llama-quantize not on PATH; used kiln.artefact.gguf_lite =="
      fi
    fi
  done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning|huggingface/tokenizers" | tee ch54/OUTPUT.txt
