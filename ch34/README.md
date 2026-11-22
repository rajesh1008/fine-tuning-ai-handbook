# Chapter 34: AI feedback, self-play and self-improvement

The lab starts from the Chapter 32 gap: a dirty Meloxicam chain that treats
body weight as the dose still scores **outcome 1.0** and **process 0.0**.

- `units.py` restates that gap, checks the official and adversarial
  constitutions as programs, and checks the STaR process and outcome filters.
- `constitution_loop.py` critiques and revises a probe set, then trains a
  student on official revisions and a student on adversarial revisions. The
  adversarial constitution is the injected failure.
- `star_bootstrap.py` runs four STaR generations with a process filter and a
  gold mix (fresh data), and four generations with an outcome filter and no
  gold mix (the self-improvement mirage).
- `spin.py` runs SPIN-style DPO with gold working as the winner and the
  current policy as the loser, then an inverted run that prefers dirty
  working.
- `ttrl.py` compares greedy decoding, majority vote over four samples, and
  oracles, then runs a short SFT on the voted test traces.
- `judge.py` asks Grok (cached, local fallback, incremental cap $0.35) to
  label process quality, to compare replies under both constitutions, and to
  chair a short debate.
- `report.py` writes the figures and the scoreboard rows.

Run from `code/` with `bash ch34/run_all.sh`. Cached steps in `results.json`
are not retrained.
