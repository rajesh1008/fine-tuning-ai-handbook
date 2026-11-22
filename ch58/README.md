# Chapter 58 lab: making inference fast on CPU

Optimisations on the Chapter 57 teaching server: a prefix cache, fp16 and int8
KV pages, speculative decoding with a 2-layer Scribe draft, and a concurrency
sweep. Every wall-clock number is a CPU measurement on this box (two intra-op
threads). Paper GPU speedups are not copied onto this card.

```
PYTHONPATH=/workspace/book2/code OMP_NUM_THREADS=2 ./ch58/run_all.sh
```

Scripts cache blocks in `results.json`. The merge is reused from
`ch54/merged_fp32.pt` and is not rewritten. The 2-layer draft is trained for
150 steps and stored under `artifacts/` (not committed). No API key is read.
Do not delete or recreate `code/.venv`.

The deliberate failure (`inject.py`) accepts every drafted token and ignores
the target check. The reserved pool size stays the same; the SOAP format
should not.
