# Chapter 41 lab — synthetic data factories, gates and collapse

A small Juniper data factory (`kiln/synth/factory.py`) generates handbook Q/A,
runs named quality gates, then trains Wren on gated, ungated and typicality-gated
mixes. `collapse_sim.py` retrains recursively for four generations.

Run, from `code/`:

    ./ch41/run_all.sh

Grok is used as a teacher when `XAI_API_KEY` is set (via `/home/box/.secrets/xai.env`).
Calls are cached in `ch41/cache_grok.json`. A local template fallback is used
when the key is missing or a call fails. The lab does not delete `code/.venv`.
