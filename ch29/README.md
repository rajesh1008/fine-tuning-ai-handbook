# Chapter 29: The preference-optimisation family

The lab starts from the Chapter 27 SFT Wren, the same start DPO and PPO used,
and trains IPO, KTO, ORPO, SimPO, length-regularised DPO and APO-zero on the
Chapter 26 clean Juno Tone pairs. The Chapter 28 DPO checkpoint is re-scored,
not retrained. A frozen copy of the start is the reference when the method
needs one. ORPO and SimPO do not.

`kiln/pref/losses.py` is the reusable core. `preference_bakeoff.py` is the
trainer, including the TRL 1.18.0 checks for IPO, KTO and APO-zero.

| Script | What it does |
|---|---|
| `preference_bakeoff.py` | Unit checks, then six-epoch runs of IPO (beta 0.1 and 1.0), KTO, ORPO, SimPO, R-DPO and APO-zero |
| `inject.py` | SimPO with the length normalisation removed |
| `kto_unpaired.py` | KTO on unpaired labels, then an imbalanced thumbs-down file |
| `try_its.py` | Sequence-level IPO, a milder R-DPO tax, and KTO with lambda_u = 2 |
| `judge.py` | Each method against SFT, DPO and PPO, a pad probe, and a cached Grok judge |
| `report.py` | Figures in `figures/ch29/` and scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it.

A hosted judge (xAI, model `grok-4.20-0309-non-reasoning`) compares replies
when `XAI_API_KEY` is set. The key is read from the environment only, never
printed or written. Answers are cached in `cache_grok.json`, so a reader
without a key can replay the same numbers from the cache, or fall back to a
local rubric rater for any uncached call. Chapter 27 and 28 judgements are
copied in at the start and are never written back to those folders.
