# Chapter 36: RL systems, rollouts, asynchrony and scale

A systems lab for Juno Dose. The box is CPU-only, so GPU utilisation
and dollar figures come from a named-assumption simulator and cost
model, not from a cluster bill. The Wren runs are real GRPO training
from `wren_ch32_cot`, with a delayed rollout copy and with LoRA at
ranks 1 and 4. The injected failure inverts the importance ratio on a
four-step-stale rollout. `configs/verl/dose.yaml` is a readable
HybridFlow starting point and is not executed here.

Run `./run_all.sh` from `code/` (or this folder's script, which cds
to `code/`). Every official number is in `OUTPUT.txt`.
