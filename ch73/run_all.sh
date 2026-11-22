#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
bash "$ROOT/projects/juno3/run_all.sh"
cp -f "$ROOT/projects/juno3/OUTPUT.txt" "$ROOT/ch73/OUTPUT.txt"
