#!/bin/bash
# Juno Lookup lab. Sources the xAI key if present; never prints it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ -f /home/box/.secrets/xai.env ]; then
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
fi
PY="${ROOT}/.venv/bin/python"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Fresh OUTPUT for this official run.
: > "$ROOT/ch63/OUTPUT.txt"
while read -r script; do
  [ -z "$script" ] && continue
  echo "---- $script ----"
  "$PY" "ch63/$script" 2>&1 | tee -a "$ROOT/ch63/OUTPUT.txt"
done < "$ROOT/ch63/ORDER"
