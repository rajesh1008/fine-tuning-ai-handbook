#!/usr/bin/env bash
# Convert, then quantise. The order is the contract.
# If llama-quantize is on PATH, this wrapper would call it on a real GGUF.
# This box falls back to the teaching writer in gguf_convert.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
python3 ch54/gguf_convert.py
if command -v llama-quantize >/dev/null 2>&1; then
  echo "== llama-quantize found, not invoked: the teaching model is not a llama.cpp GGUF =="
else
  echo "== llama-quantize not on PATH; used kiln.artefact.gguf_lite =="
fi
