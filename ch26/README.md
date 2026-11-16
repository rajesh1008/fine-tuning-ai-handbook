# Chapter 26: Preferences and reward models

The lab builds a Juno Tone preference dataset of client-facing veterinary
replies, measures annotator agreement, trains a Bradley-Terry reward model on a
tiny causal transformer (and a hashed n-gram baseline), and evaluates both in
the style of RewardBench: held-out pairs plus Juniper-specific safety,
sycophancy and length probes. It also measures the shifting-baseline problem
and injects a length shortcut.

`kiln/rewards/bt_reward_model.py` is the reusable core. `annotation_tool/`
presents pairs, records labels and aggregates votes. `rm_eval.py` is the
evaluation suite.

| Script | What it does |
|---|---|
| `dataset.py` | Expand the tone bank, optionally add hosted synthetic deltas, write `data/juno_tone_pairs.jsonl` |
| `agreement.py` | Simulate Helen, Sam and a crowd annotator; Cohen and Fleiss kappas |
| `train_rm.py` | Train the tiny BT transformer and the n-gram ranker |
| `rm_eval.py` | RewardBench-style probes, accuracy vs agreement, generative rater comparison |
| `shifting.py` | Train on obvious (stage A) pairs, test on close (stage B) pairs |
| `inject.py` | Pad every chosen reply so the RM can learn a length shortcut |
| `try_its.py` | Label flips, delta-only vs coarse-only training, majority-vote labels |
| `report.py` | Figures in `figures/ch26/` and scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it.

A hosted rater (xAI, model `grok-4.20-0309-non-reasoning`) is used for
synthetic deltas and for the generative-RM comparison when `XAI_API_KEY` is
set. The key is read from the environment only, never printed or written.
Answers are cached in `cache_grok.json`, so a reader without a key can replay
the same numbers from the cache, or fall back to a local rubric rater for any
uncached call.
