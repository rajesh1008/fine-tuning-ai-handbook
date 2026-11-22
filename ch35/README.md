# Chapter 35: Reward hacking, over-optimisation and training stability

The lab starts from the Chapter 32 CoT clerk and asks what happens when the
training reward is a proxy the clerk can game.

- `units.py` restates the 12 kg Meloxicam gap, scores format, length and
  sycophancy proxies, and checks TIS clipping and early-stop on gold.
- `proxy_rl.py` runs GRPO with an official process reward, a format-only
  proxy, a length-only proxy, a sycophancy proxy that pays for agreeing with
  a planted wrong amount, and a low-temperature, no-KL collapse run.
- `tis_correction.py` samples from fake-quantised logits as a stand-in for a
  low-precision rollout engine, then trains with an uncorrected mismatch,
  with truncated importance sampling at C=2, and with the importance ratio
  inverted (the injected failure).
- `judge.py` asks Grok (cached, local fallback, incremental cap $0.25) to
  compare official gold working with a planted-amount agreement.
- `report.py` writes the figures and the scoreboard rows.
- `kiln/rl/monitors.py` holds the reusable gap, early-stop, entropy, length
  and TIS helpers.

Run from `code/` with `bash ch35/run_all.sh`. Cached steps in `results.json`
are not retrained. Weights are gitignored.
