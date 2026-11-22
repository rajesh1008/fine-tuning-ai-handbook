#!/usr/bin/env bash
# Official Chapter 36 run. CPU only. No keys are printed.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f /home/box/.secrets/xai.env ]; then set -a; . /home/box/.secrets/xai.env; set +a; fi
export PYTHONPATH="$PWD:$PWD/ch36:$PWD/ch32"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
: > ch36/OUTPUT.txt
ORDER=$(grep -v '^#' ch36/ORDER | grep -v '^$')
{
  for f in $ORDER; do
    echo "######## ch36/$f"
    if [ "$f" = "report.py" ]; then
      flock /tmp/book2-score.lock ./.venv/bin/python "ch36/$f"
    else
      ./.venv/bin/python "ch36/$f"
    fi
  done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning" | tee ch36/OUTPUT.txt
