# Chapter 57 lab: a teaching LLM server on CPU

A from-scratch serving stack for the Chapter 24 Scribe merge: a paged KV cache,
a continuous-batching scheduler, and an OpenAI-compatible FastAPI wrapper.
Every wall-clock number is a CPU measurement on this box (two intra-op threads).
No GPU timings are invented.

```
PYTHONPATH=/workspace/book2/code OMP_NUM_THREADS=2 ./ch57/run_all.sh
```

Scripts cache blocks in `results.json`. The merge is reused from `ch54/merged_fp32.pt`
and is not rewritten. No API key is read. `fastapi` and `uvicorn` must be installed
in `code/.venv`; do not delete or recreate that environment.

The deliberate failure (`inject.py`) swaps two in-flight page tables. The reserved
pool size stays the same; the SOAP format should not.
