#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export OMP_NUM_THREADS=2
PY=./.venv/bin/python
$PY ch61/best_of_n.py
$PY ch61/train_rm.py
$PY ch61/score.py
$PY ch61/scribe_ttc.py
$PY ch61/optillm_proxy_demo.py
$PY ch61/try_its.py
$PY ch61/inject.py
$PY ch61/report.py
