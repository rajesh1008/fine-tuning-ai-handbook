#!/bin/bash
# Does not delete or recreate code/.venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):$(pwd)/ch45"
export PYTHONUNBUFFERED=1
: > ch45/OUTPUT.txt
while read -r script; do
  [ -z "$script" ] && continue
  .venv/bin/python -u "ch45/$script" 2>&1 | tee -a ch45/OUTPUT.txt
done < ch45/ORDER
