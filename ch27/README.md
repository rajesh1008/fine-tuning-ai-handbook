# Chapter 27: RLHF with PPO

The lab starts from a fresh Wren, supervised-fine-tunes it on capped Juno Tone
replies, and then runs clipped PPO against the Chapter 26 Bradley-Terry reward
model. A frozen copy of the SFT policy is the reference. A small value head on
the actor trunk is the critic. Advantages are GAE, with a KL penalty in the
reward and minibatch epochs on each rollout.

`kiln/rl/ppo.py` is the reusable core. `ppo_tone.py` is the trainer.

| Script | What it does |
|---|---|
| `sft_policy.py` | Train Wren on capped gold Tone replies and record RM scores |
| `ppo_tone.py` | Unit checks, then 16 iterations of clipped, KL-regularised PPO |
| `sweep.py` | The same start without clipping, without the KL term, or without both |
| `inject.py` | Ratio computed against the reference, or against the current log-probs |
| `try_its.py` | No advantage normalisation, four epochs, a tighter KL coefficient |
| `judge.py` | Length-pad probe and a cached Grok (or local) pairwise judge |
| `report.py` | Figures in `figures/ch27/` and scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it.

A hosted judge (xAI, model `grok-4.20-0309-non-reasoning`) compares replies
when `XAI_API_KEY` is set. The key is read from the environment only, never
printed or written. Answers are cached in `cache_grok.json`, so a reader
without a key can replay the same numbers from the cache, or fall back to a
local rubric rater for any uncached call.
