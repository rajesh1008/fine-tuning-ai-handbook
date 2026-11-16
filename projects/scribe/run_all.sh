#!/usr/bin/env bash
# Same sequence as `make all`. Use this when GNU make is not installed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
if [ -f /home/box/.secrets/xai.env ]; then
  set -a
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
  set +a
fi
PY="${PY:-$ROOT/.venv/bin/python}"
export PYTHONPATH="$ROOT:$HERE${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
ORDER="${HERE}/ORDER"
{
  for f in $(cat "$ORDER"); do
    echo "######## projects/scribe/$f"
    "$PY" "$HERE/$f"
  done
} 2>&1 | grep --line-buffered -v -E '^\s*(Warning|warning)|warn\(|Loading weights|torch_dtype|Some weights of|This IS expected|This IS NOT expected|You should probably TRAIN|use_cache=True|Gradient checkpointing' | tee "$HERE/OUTPUT.txt"
