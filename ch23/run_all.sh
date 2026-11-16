#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
# Hosted LLM key, if present; never printed. Local ollama is the fallback.
if [ -f /home/box/.secrets/xai.env ]; then
  set -a
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
  set +a
fi
export PY="${PY:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD:$PWD/ch23${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
{
  for f in $(cat ch23/ORDER); do echo "######## ch23/$f"; ${PY:-python3} ch23/$f; done
} 2>&1 | grep --line-buffered -v -E '^\s*(Warning|warning)|warn\(|Loading weights|torch_dtype|Some weights of|This IS expected|This IS NOT expected|You should probably TRAIN|use_cache=True|Gradient checkpointing' | tee ch23/OUTPUT.txt
