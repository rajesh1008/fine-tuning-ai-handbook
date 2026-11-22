"""Deliberate failure: the policy is used as its own reference.

The implicit reward is then identically zero, the loss sits at log 2, and the
held-out reward should stay close to the supervised start.
"""
from common import (
    BATCH, BETA, EPOCHS, INJECT_NAME, LR, SEED, SFT_NAME, cached, clean_pairs,
    unique_prompts,
)
from dpo_tone import train_dpo


def main():
    def run(log):
        train = clean_pairs("train")
        test = unique_prompts("test")
        return train_dpo(log, SFT_NAME, train, test, BETA, LR, EPOCHS, BATCH,
                         INJECT_NAME, tag="inject", eval_every=2, freeze_ref=False,
                         seed=SEED)
    cached("inject_selfref", run, ckpt=INJECT_NAME)


if __name__ == "__main__":
    main()
