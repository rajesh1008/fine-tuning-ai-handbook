# Chapter 14 • Speed run: SFT and RL from scratch

Run from the code root:

```sh
bash ch14/run_all.sh
```

Everything here is pure PyTorch on Wren (the 771k-parameter byte-level transformer from Chapter 5), on the CPU,
with two threads. No model downloads and no API keys.

The task (`kiln/speedrun/task.py`) is fluid totals: `fluids 23ml+48ml=` -> `71ml`. All 8,100 pairs of volumes
from 10 to 99 are split once by seed into 7,600 training pairs and 500 held-out pairs. The "clerk" demonstrations
drop the carry on 40% of carry problems. The reward is 1 for the exact total on the first line, else 0.

- `task_demo.py` prints the split, the clerk's errors and the reward on hand-written completions.
- `sft_run.py` evaluates the Chapter 5 checkpoint, then runs SFT (`kiln/speedrun/sft_loop.py`) on clean and clerk demonstrations.
- `rl_run.py` runs group-baseline REINFORCE (`kiln/speedrun/rl_loop.py`, GRPO without clipping or KL) from the clerk's SFT model.
- `probe_before_after.py` compares answer log-probabilities, per-layer weight change and loss on Juniper notes across checkpoints.
- `inject.py` is the deliberate failure: greedy rollouts, so every group is flat and the gradient is zero.
- `try_its.py` holds the variations: RL from the base model, groups of two versus eight, no baseline, and longer clean SFT.
- `report.py` prints the comparison and supervision budget, writes `figures/ch14/*.png` and records the scoreboard rows.

Each stage caches its log and numbers in `results.json` and its checkpoint in `checkpoints/` (not committed), so
reruns reprint the recorded output. Delete `results.json` to train again. The scenarios are synthetic.
