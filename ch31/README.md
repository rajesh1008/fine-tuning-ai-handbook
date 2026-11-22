# Chapter 31 lab: Reinforcement learning with verifiable rewards

Juno Dose, trained with GRPO from Chapter 30, but scored by a checker rather
than the Chapter 26 Tone reward model. A thank-you pad does not change the
Dose reward; it still changes the learned scorer.

- `kiln/rewards/verifiers/` — maths, a tiny import-free code sandbox,
  instruction-following constraints, and the Dose verifier.
- `envs/dose_env/` — a one-step environment over the Chapter 9 synthetic
  formulary.
- `sft_dose.py` — a short supervised warm start from the clerk Wren, with
  safety prompts held out of SFT.
- `rlvr_train.py` — GRPO with the Dose verifier.
- `inject.py` — the deliberate failure: a verifier that treats body weight
  as the dose in milligrams.
- `try_its.py` — format-only rewards, random rewards, the Tone RM, and
  one-example RL.
- `passk_analysis.py` — pass@k and a sigmoid fit of the training curve.

Run `bash ch31/run_all.sh` from `code/`. Do not delete or recreate `code/.venv`.
