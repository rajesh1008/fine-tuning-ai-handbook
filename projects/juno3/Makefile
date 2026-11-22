# Documented for the public repository.
# This box has no GNU make. Official capstone numbers come from run_all.sh,
# which runs the same stages in the same order.
.PHONY: all units brief gate reeval figures release

ROOT ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
export PYTHONPATH := $(ROOT)
export PYTHONHASHSEED := 0

all: release

units:
	python3 $(ROOT)/projects/juno3/units.py

brief gate: units
	python3 $(ROOT)/projects/juno3/release_gate.py

reeval: gate
	python3 $(ROOT)/projects/juno3/reeval.py

figures: reeval
	flock /tmp/book2-score.lock python3 $(ROOT)/projects/juno3/report.py

release: figures
