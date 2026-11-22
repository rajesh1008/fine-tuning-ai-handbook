# Chapter 30 lab: GRPO and the critic-free family

From-scratch Group Relative Policy Optimisation on the Chapter 27 Tone SFT
checkpoint, scored by the Chapter 26 reward model. There is no critic.
Advantages are computed from a group of G completions that share a prompt.

- `kiln/rl/grpo_from_scratch.py` — advantages, importance ratios, the clipped
  surrogate, Dr. GRPO / DAPO reductions, GSPO sequence ratios, SAPO, TROLL
  shrink and DAPO overlong shaping. Unit-tested against a TRL 1.18.0-faithful
  reimplementation.
- `grpo_variants.py` — default GRPO, Dr. GRPO, DAPO (clip-higher + overlong
  shaping) and GSPO.
- `inject.py` — the deliberate failure: G=1, so every advantage is zero.
- `try_its.py` — SAPO, a length tax, G=8, and TROLL ratio-variance shrink.
- `judge.py` — held-out Grok (or local fallback) pairwise judgements.
- `configs/trl/grpo_dose.yaml` — a one-GPU TRL / Unsloth starting config for
  the Dose run in Chapter 31. It is not executed on this CPU-only box.

Run `bash ch30/run_all.sh` from `code/`, or from this folder. Results are
cached in `results.json` so a restarted run reprints earlier logs and skips
work that already has a checkpoint.
