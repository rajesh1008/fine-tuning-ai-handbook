#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="/workspace/book2/code"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
PY="${PY:-/workspace/book2/code/.venv/bin/python}"
while read -r script; do
  case "$script" in ""|\#*) continue ;; esac
  echo "=== $script ==="
  "$PY" "ch57/$script"
done < ch57/ORDER
