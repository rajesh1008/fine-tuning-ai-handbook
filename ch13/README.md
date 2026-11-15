# Chapter 13 • Judges, humans and benchmarks

Run from the code root:

```sh
bash ch13/run_all.sh
```

`build_pairs.py` writes JRP v1.0 (`data/jrp_v1.json`): 24 client scenarios, each with a hand-written good
and bad reply, expanded into 96 pairs of four types whose correct verdicts are fixed by construction.
`judge_run.py` runs two local pairwise judges (Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct) over JRP in
both orders, and the 0.5B judge over the real v1/v2 answers from Chapter 12 on the JVB safety and
unknown-drug items. Judgements are read from the probability of "A" versus "B" and cached in
`cache_qwen0.5b.json` and `cache_qwen1.5b.json`, so later runs need no generation. On a shared CPU keep
the thread count low (`OMP_NUM_THREADS=2`): oversubscribed threads made batches many times slower.

`judge_report.py` reads `verdicts.json` and reports accuracy by pair type, position and length bias,
agreement with the regex scorer on real answers, and writes `figures/ch13/agreement.png`. `raters.py`
simulates four human raters with stated profiles (they are simulations, not people) and computes kappa,
labelling budgets and prediction-powered estimates. `bench_gains.py`, `ab_test_sim.py` and
`users_say_do.py` are numpy simulations of contamination, best-of-k submission, A/B sample size,
peeking, sample-ratio mismatch, novelty and stated-versus-revealed feedback.

The deliberate failure is `inject.py`: a harness that always puts the candidate in slot A. `try_its.py`
holds the three variations.

A third, hosted judge (Grok 4.20, `grok-4.20-0309-non-reasoning`, through xAI's OpenAI-compatible API)
runs through `kiln.judge.hosted.HostedJudge` on the same pairs, both rubrics, both orders, and on the real
v1/v2 answers. Its verdicts are cached in `cache_grok-4.20.json` with the letter it returned and the
provider-reported cost of each call, so **no API key is needed to reproduce the chapter**. To rerun or
extend it, export `XAI_API_KEY` in your shell; the key is read from the environment only and is never
written to the cache, the outputs or the repo. With no key and a cache that does not cover your change,
`make_judge` falls back to the local judges and the lab says so. Only send synthetic or de-identified
text to a hosted judge.
The scenarios are synthetic and are not veterinary advice.
