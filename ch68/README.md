# Chapter 68 lab

Compliance pack templates, leftover-in-weights scoring, a coefficient-noise privacy sketch, and a three-site federated average.

- `compliance_pack/templates` are blank checklists, not legal advice.
- `compliance_pack/honest` keeps an inventory and requires a leftover probe on `unlearn_honest.pt`.
- `compliance_pack/injected` marks the DSR complete, waives the probe, leaves **0113-555-0142** in a log, and still points at `facts.pt`.
- `pii_weights.py` re-scores the official Chapter 67 Wren checkpoints.
- `dp_fed.py` plants a canary token, applies output noise, and averages hashed site-level logistic fits.

From `code/`, run `bash ch68/run_all.sh`. Needs `ch37/artifacts/mid_anneal.pt` and `ch67/artifacts/*.pt`. No hosted API calls.
