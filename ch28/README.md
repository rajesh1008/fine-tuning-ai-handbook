# Chapter 28: Direct preference optimisation

The lab starts from the Chapter 27 SFT Wren, the same start PPO used, and
trains DPO on the Chapter 26 clean Juno Tone preference pairs. A frozen copy
of the SFT policy is the reference. There is no reward model in the update.
The Chapter 26 Bradley-Terry model is used only as a held-out scorer, next to
a length-pad probe and a cached Grok (or local) pairwise judge.

`kiln/pref/dpo_from_scratch.py` is the reusable core. `dpo_tone.py` is the
trainer, including the TRL 1.18.0 loss check.

| Script | What it does |
|---|---|
| `dpo_tone.py` | Unit checks, TRL comparison, then six epochs of DPO |
| `sweep.py` | The same start at beta 0.05, 0.3 and 1.0 |
| `inject.py` | The policy used as its own reference |
| `try_its.py` | Length-normalised log-probs, a lower learning rate, pad pairs left in |
| `iterative.py` | One on-policy round, labelled by the reward model, checked by Grok |
| `judge.py` | SFT vs DPO vs PPO, the pad probe, and a cached Grok judge |
| `report.py` | Figures in `figures/ch28/` and scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it.

A hosted judge (xAI, model `grok-4.20-0309-non-reasoning`) compares replies
when `XAI_API_KEY` is set. The key is read from the environment only, never
printed or written. Answers are cached in `cache_grok.json`, so a reader
without a key can replay the same numbers from the cache, or fall back to a
local rubric rater for any uncached call.
