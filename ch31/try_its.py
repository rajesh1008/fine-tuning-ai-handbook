"""Three alternative scorers on the same SFT start: format-only, random, and the Tone RM.

A fourth try-it trains on a single prompt, the 'one-example RL' setting.
"""
from common import ONE_NAME, RANDOM_NAME, SPURIOUS_NAME, TONE_NAME, cached
from envs.dose_env import make_splits
from rlvr_train import RLVRConfig, train


def main():
    train_rows, _ = make_splits(seed=31)
    one = next(r["prompt_id"] for r in train_rows if r["kind"] == "numeric" and r["drug"] == "meloxicam")
    runs = {
        "spurious": RLVRConfig(name="spurious", ckpt=SPURIOUS_NAME, reward="spurious", seed=32),
        "random": RLVRConfig(name="random", ckpt=RANDOM_NAME, reward="random", seed=33),
        "tone_rm": RLVRConfig(name="tone_rm", ckpt=TONE_NAME, reward="tone", seed=34),
        "one_example": RLVRConfig(name="one_example", ckpt=ONE_NAME, reward="dose",
                                  train_slice=one, seed=35, iters=16),
    }
    for key, cfg in runs.items():
        cached(key, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
