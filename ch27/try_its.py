"""Three variations: no advantage normalisation, four minibatch epochs, a tighter KL leash."""
from common import cached
from ppo_tone import PPOConfig, train_ppo


def main():
    def no_norm(log):
        cfg = PPOConfig(name="try_no_norm", adv_norm=False, seed=27, iters=16)
        log("try-it: GAE advantages are not normalised across kept tokens")
        return train_ppo(cfg, log, save_name="wren_ch27_try_no_norm")
    cached("try_no_norm", no_norm, ckpt="wren_ch27_try_no_norm")

    def more_epochs(log):
        cfg = PPOConfig(name="try_epochs4", n_epochs=4, seed=27, iters=16)
        log("try-it: four minibatch epochs on each rollout instead of two")
        return train_ppo(cfg, log, save_name="wren_ch27_try_epochs4")
    cached("try_epochs4", more_epochs, ckpt="wren_ch27_try_epochs4")

    def tight_kl(log):
        cfg = PPOConfig(name="try_beta02", beta=0.20, seed=27, iters=16)
        log("try-it: KL coefficient in the reward is 0.20 instead of 0.05")
        return train_ppo(cfg, log, save_name="wren_ch27_try_beta02")
    cached("try_beta02", tight_kl, ckpt="wren_ch27_try_beta02")


if __name__ == "__main__":
    main()
