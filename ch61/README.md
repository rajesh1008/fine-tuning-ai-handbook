# Chapter 61 — Test-time compute for small specialists

Best-of-N, self-consistency and verifier reranking for Juno Dose (the Chapter 31
SFT Wren) and Juno Scribe, measured on this CPU. OptiLLM, vLLM and SGLang are
not installed; `optillm_proxy_demo.py` is a teaching proxy with the same
strategy names.

Energy columns are CPU seconds times 15 W or 45 W. This box has no RAPL
counter. Chapter 32 owns budget forcing and pass@k on reasoning traces; this
lab does not write those files.

```
PYTHONPATH=/workspace/book2/code OMP_NUM_THREADS=2 ./ch61/run_all.sh
```

Do not delete or recreate `code/.venv`.
