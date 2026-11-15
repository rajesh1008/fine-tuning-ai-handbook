#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python   # peft/trl may live in a project venv
{
  for f in $(cat ch08/ORDER); do echo "######## ch08/$f"; $PY ch08/$f; done
} 2>&1 | grep --line-buffered -v -E "Warning|warn\(|Loading weights|torch_dtype|USDT:" | tee ch08/OUTPUT.txt
