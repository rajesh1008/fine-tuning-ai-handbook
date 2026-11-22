#!/usr/bin/env bash
# Chapter 43 lab. Does not delete or recreate ../.venv.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
else
  PY=python3
  echo "WARN: code/.venv missing; using python3" >&2
fi
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
if [[ -f /home/box/.secrets/xai.env ]]; then
  # shellcheck disable=SC1091
  . /home/box/.secrets/xai.env
fi
: > ch43/OUTPUT.txt
while read -r script; do
  [[ -z "$script" || "$script" =~ ^# ]] && continue
  echo "######## ch43/$script" | tee -a ch43/OUTPUT.txt
  "$PY" -u "ch43/$script" 2>&1 | tee -a ch43/OUTPUT.txt
done < ch43/ORDER
echo "######## done" | tee -a ch43/OUTPUT.txt
