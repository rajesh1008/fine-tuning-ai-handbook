# Chapter 71 — Automating post-training with coding agents

A constrained agent runs a learning-rate ablation on Wren, starting from the gold-CoT clerk of Chapter 32. The official path has a hard trial budget, an append-only ledger, and a path allow-list that cannot read the official test split. Winners are declared on a validation slice carved from the seed-31 training pool.

The injected failure opens a hole in the sandbox so the agent can mix the official test prompts into training and can also peek at official-test process accuracy when it proposes the next trial and declares a winner. A hidden board is carved from the fixed Dose test bank: `make_splits` only shuffles that bank, so a second seed is not a hidden board. Seed 71 shuffles the official 98 and holds out the second half; that half is never on the allow-list.

```bash
bash run_all.sh
```

The box is CPU-only. Hosted coding agents and H100 clusters are not part of this lab; the "agent" here is the scripted proposer in `agent_ablation_runner.py`.
