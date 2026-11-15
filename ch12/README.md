# Chapter 12 • Evaluation first

Run from the code root:

```sh
bash ch12/run_all.sh
```

The scripts build the frozen 272-item Juniper Vet Bench, evaluate an oracle,
Juno-Rules and two prompted Qwen2.5-0.5B-Instruct systems, then calculate
paired comparisons, release gates, regression diffs, calibration and section
sizes. `OUTPUT.txt` records the real run; `runs.json` stores per-item results.
`ORDER` is the execution order. No API key or paid endpoint is required.

The first run needs the locally available Qwen2.5 base and instruct checkpoints.
Model outputs are cached in `llm_cache.json` for later offline replay. Remove
that cache only to rerun generation. The initial run is much slower than cache
replay, especially on a shared CPU. New generations use left-padded batches;
minor hardware and numerical changes can change greedy answers.

The deliberate failure is `inject.py`: it drops unparseable answers from the
denominator. Its coverage guard and the honest summary show the resulting bias.
`try_its.py` contains the three worked variations. See the manuscript for the
limits of the synthetic clinical fixtures; the formulary is not medical advice.

The cache keys are system names and item IDs: for this frozen lab only. If you
change prompts, models, decoding or the bench, clear or rename the cache. A
production cache must include all configuration hashes.
