#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/workspace/book2/code/.venv/bin/python}"
export PYTHONPATH="/workspace/book2/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2
: > OUTPUT.txt
while read -r script; do
  [ -z "$script" ] && continue
  echo "######## ch56/${script}" | tee -a OUTPUT.txt
  "$PY" -u "$script" 2>&1 | tee -a OUTPUT.txt
done < ORDER
