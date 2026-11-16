# Chapter 25: Reinforcement learning for language models, from first principles

The lab starts from the Chapter 14 clerk-SFT Wren (`checkpoints/wren_ch14_sft_noisy.pt`,
copied to `wren_ch25_sft.pt`) and the same fluid-total checker. Rewards are shifted
(10 if the completion is the exact total, 1 otherwise) so a missing baseline is
visible in the gradient. `kiln/rl/pg_core.py` holds the estimators.

| Script | What it does |
|---|---|
| `sft_start.py` | Snapshot the starting checkpoint and record greedy, sampled and notes-loss scores |
| `reinforce_vs_baseline.py` | Gradient variance of REINFORCE with no / mean / group / GAE advantages, then 80 training steps of each |
| `kl_regularised.py` | The same group-baseline update with and without a KL term, on exact and loose rewards |
| `confident_reward.py` | Reward the policy for being confident, with and without a mix of the task reward |
| `inject.py` | A sign error in the advantage, and a missing stop-gradient through the GAE critic |
| `try_its.py` | Leave-one-out baseline, group-std normalisation, binary vs shifted variance |
| `report.py` | Tables, figures, scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in `results.json`;
delete a key to rerun it. No API key is required.
