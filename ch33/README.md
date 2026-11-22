# Chapter 33 — Process rewards, rubrics and judges as rewards

The lab starts from the Chapter 32 gap: a dirty Meloxicam chain that treats
body weight as the dose still scores **outcome 1.0** and **process 0.0**.

- `units.py` restates that gap, checks step aggregation, and scores official,
  process-blind, format-only and outcome-only Dose rubrics, plus a Tone rubric
  that does not reward a thank-you pad.
- `prm_train.py` fits a hash-ngram process reward model on gold versus dirty
  work steps, and an injected outcome-labelled model on the same traces.
- `search.py` runs best-of-4 selection on the CoT start, and scores the 12 kg
  gold and dirty branches.
- `rubric_rl.py` runs GRPO from the CoT start under the official rubric,
  outcome only, a process-blind rubric, and format only. The process-blind
  run is the injected failure.
- `tone_eval.py` scores Juno Tone SFT, PPO and DPO with the learned reward
  model and with a printed rubric, including the thank-you pad.
- `judge.py` asks Grok (cached, local fallback, incremental cap $0.35) to
  label process quality and to compare gold versus dirty traces.
- `report.py` writes the figures and the scoreboard rows.

Run from `code/` with `bash ch33/run_all.sh`. Cached steps in `results.json`
are not retrained. Set `PYTHONHASHSEED=0` so the hash-ngram model is stable.
