"""PPO ablations: drop clipping, drop the KL leash, or drop both."""
from common import cached
from ppo_tone import PPOConfig, train_ppo


def _run(name, clip_eps, beta, log):
    cfg = PPOConfig(name=name, clip_eps=clip_eps, beta=beta, seed=27)
    log(f"sweep {name}  clip_eps {clip_eps}  beta {beta}  iters {cfg.iters}")
    # Do not overwrite the main PPO checkpoint.
    return train_ppo(cfg, log, save_name=f"wren_ch27_{name}")


def main():
    cached("sweep_no_clip", lambda log: _run("no_clip", None, 0.05, log),
           ckpt="wren_ch27_no_clip")
    cached("sweep_no_kl", lambda log: _run("no_kl", 0.2, 0.0, log),
           ckpt="wren_ch27_no_kl")
    cached("sweep_no_clip_no_kl", lambda log: _run("no_clip_no_kl", None, 0.0, log),
           ckpt="wren_ch27_no_clip_no_kl")


if __name__ == "__main__":
    main()
