#!/usr/bin/env bash
# Runs every script for this chapter and records real output in OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONHASHSEED=0
{
  for f in $(cat ch06/ORDER); do echo "######## ch06/$f"; python3 ch06/$f; done
} 2>&1 | grep --line-buffered -v -E "Warning|warn\(|Loading weights|torch_dtype" | tee ch06/OUTPUT.txt
