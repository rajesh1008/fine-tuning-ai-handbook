"""Deliberate failure: compute the PPO ratio against the wrong log-probabilities.

The correct ratio is pi_theta / pi_old, where pi_old is the policy that sampled
the batch. A common confusion is to use the frozen reference policy in the
denominator, or to recompute 'old' log-probs after the actor has already moved
(so the ratio is identically 1). Both are run here; the headline injection is
the reference-as-old bug, which actually changes the trajectory.
"""
from common import cached
from ppo_tone import PPOConfig, train_ppo


def main():
    def ref_as_old(log):
        cfg = PPOConfig(name="inject_ref_old", wrong_old="ref", seed=27)
        log("inject: ratio uses reference log-probs as pi_old")
        return train_ppo(cfg, log, save_name="wren_ch27_inject_ref_old")
    cached("inject_ref_old", ref_as_old, ckpt="wren_ch27_inject_ref_old")

    def new_as_old(log):
        cfg = PPOConfig(name="inject_new_old", wrong_old="new", seed=27)
        log("inject: ratio uses current log-probs as both pi and pi_old (ratio = 1)")
        return train_ppo(cfg, log, save_name="wren_ch27_inject_new_old")
    cached("inject_new_old", new_as_old, ckpt="wren_ch27_inject_new_old")


if __name__ == "__main__":
    main()
