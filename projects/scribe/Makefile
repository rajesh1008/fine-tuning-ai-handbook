# Juno Scribe case study, Chapter 24.
# Usage, from this directory or from the repo root:
#   make -C projects/scribe all
# Loads XAI_API_KEY from /home/box/.secrets/xai.env if that file exists; never prints it.
# Falls back to a local heuristic (and to ollama, if it is running) when the key is unset.

SHELL := /bin/bash
ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
PY    := $(ROOT)/.venv/bin/python
HERE  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ORDER := prepare.py train_first.py train_ship.py evaluate.py package_run.py try_its.py report.py
XAI   := /home/box/.secrets/xai.env
export PYTHONPATH := $(ROOT):$(HERE)
export PYTHONHASHSEED := 0
export TOKENIZERS_PARALLELISM := false
export HF_HUB_OFFLINE := 1

.PHONY: all data first train eval package report output clean

all: output

data: ; $(MAKE) run SCRIPT=prepare.py
first: ; $(MAKE) run SCRIPT=train_first.py
train: ; $(MAKE) run SCRIPT=train_ship.py
eval: ; $(MAKE) run SCRIPT=evaluate.py
package: ; $(MAKE) run SCRIPT=package_run.py
report: ; $(MAKE) run SCRIPT=report.py

output:
	@cd "$(ROOT)" && \
	  if [ -f "$(XAI)" ]; then set -a; . "$(XAI)"; set +a; fi && \
	  export PY="$(PY)" PYTHONPATH="$(ROOT):$(HERE)" PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 && \
	  { for f in $(ORDER); do echo "######## projects/scribe/$$f"; "$(PY)" "$(HERE)/$$f"; done; } 2>&1 \
	  | grep --line-buffered -v -E '^\s*(Warning|warning)|warn\(|Loading weights|torch_dtype|Some weights of|This IS expected|This IS NOT expected|You should probably TRAIN|use_cache=True|Gradient checkpointing' \
	  | tee "$(HERE)/OUTPUT.txt"

run:
	@cd "$(ROOT)" && \
	  if [ -f "$(XAI)" ]; then set -a; . "$(XAI)"; set +a; fi && \
	  PYTHONPATH="$(ROOT):$(HERE)" PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
	  "$(PY)" "$(HERE)/$(SCRIPT)"

clean:
	rm -f "$(HERE)/results.json" "$(HERE)/OUTPUT.txt"
	rm -rf "$(HERE)/artifacts" "$(HERE)/data"/*.jsonl "$(HERE)/data"/manifest.json
