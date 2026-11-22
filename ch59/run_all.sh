#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
PY="${PY:-/workspace/book2/code/.venv/bin/python}"
while IFS= read -r s; do
  [[ -z "$s" || "$s" == \#* ]] && continue
  echo "===== $s ====="
  "$PY" "ch59/$s"
done < ch59/ORDER
