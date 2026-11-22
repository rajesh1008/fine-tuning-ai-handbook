#!/usr/bin/env bash
# Official Chapter 72 run. CPU only. No keys are printed.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f /home/box/.secrets/xai.env ]; then set -a; . /home/box/.secrets/xai.env; set +a; fi
export PYTHONPATH="$PWD:$PWD/ch72:$PWD/ch71:$PWD/ch32"
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
: > ch72/OUTPUT.txt
ORDER=$(grep -v '^#' ch72/ORDER | grep -v '^$')
{
  for f in $ORDER; do
    echo "######## ch72/$f"
    if [ "$f" = "report.py" ]; then
      flock /tmp/book2-score.lock ./.venv/bin/python "ch72/$f"
    else
      ./.venv/bin/python "ch72/$f"
    fi
  done
} 2>&1 | grep --line-buffered -v -E "^\[transformers\]|Warning|warn\(|UserWarning" | tee ch72/OUTPUT.txt
