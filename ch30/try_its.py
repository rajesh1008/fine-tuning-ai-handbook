"""Three try-its on the same SFT start: SAPO, a length tax, G=8, and an R²VPO-inspired ratio-variance shrink.

Each run is a full 16-iteration training, so the scoreboard can compare them
to default GRPO on the same prompts, reward model and seed family.
"""
from common import G8_NAME, SAPO_NAME, TAX_NAME, R2VPO_NAME, cached
from grpo_variants import GRPOConfig, train


RUNS = {
    "sapo": GRPOConfig(name="sapo", ckpt=SAPO_NAME, loss_type="sapo", scale="group", seed=31),
    "length_tax": GRPOConfig(name="length_tax", ckpt=TAX_NAME, length_tax=0.02, seed=32),
    "g8": GRPOConfig(name="g8", ckpt=G8_NAME, group=8, batch=2, seed=33),
    "r2vpo": GRPOConfig(name="r2vpo", ckpt=R2VPO_NAME, troll_cap=0.25, seed=34),
}


def main():
    for key, cfg in RUNS.items():
        cached(key, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
