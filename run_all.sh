#!/usr/bin/env bash
# Run every chapter's labs in order; each chapter writes its own OUTPUT.txt.
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
python3 -m kiln.juniper > /dev/null      # regenerate the deterministic fixtures
for d in ch0*/ ch[1-9]*/; do if [ -x "$d/run_all.sh" ]; then "$d/run_all.sh"; fi; done
