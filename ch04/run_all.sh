#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
{
  for f in $(cat ch04/ORDER); do echo "######## ch04/$f"; python3 ch04/$f; done
} 2>&1 | grep --line-buffered -v -E "Warning|warn\(|Loading weights|torch_dtype" | tee ch04/OUTPUT.txt
