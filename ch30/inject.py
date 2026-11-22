"""Injected failure: train GRPO with a group of one completion per prompt.

The group mean is then the only reward, every advantage is zero, and the
clipped surrogate cannot move the policy. The loss sits at zero, the
checkpoint matches the SFT starting point, and the file is the same size as a
successful run.
"""
from common import INJECT_NAME, cached
from grpo_variants import GRPOConfig, train, unit_checks


def main():
    # Re-print the G=1 identity so OUTPUT.txt carries the diagnosis next to the run.
    def remind(log):
        from kiln.rl import group_advantages
        import torch
        g1 = group_advantages(torch.tensor([1.0, 3.0, -2.0]), group=1, scale="group")
        log(f"inject diagnosis  G=1 advantages {g1.tolist()}  (must be all zeros)")
        return g1.tolist()
    cached("inject_diagnosis", remind)
    cfg = GRPOConfig(name="inject_g1", ckpt=INJECT_NAME, group=1, seed=30)
    cached("inject_g1", lambda log: train(cfg, log), ckpt=INJECT_NAME)


if __name__ == "__main__":
    main()
