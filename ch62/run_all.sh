#!/bin/bash
# Does not delete or recreate code/.venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd):$(pwd)/ch62"
export PYTHONUNBUFFERED=1
# Load the hosted key if present; never print it.
if [ -f /home/box/.secrets/xai.env ]; then
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
fi
: > ch62/OUTPUT.txt
while read -r script; do
  [ -z "$script" ] && continue
  echo "######## ch62/$script" >> ch62/OUTPUT.txt
  .venv/bin/python -u "ch62/$script" 2>&1 | tee -a ch62/OUTPUT.txt
done < ch62/ORDER
