"""Three variations: sequence-level IPO, a milder R-DPO tax, and KTO with lambda_u = 2 on paired data."""
from common import EPOCHS, SEED, SFT_NAME, cached, clean_pairs, unique_prompts
from preference_bakeoff import train_family


def main():
    train = clean_pairs("train")
    test = unique_prompts("test")

    def run_ipo_seq(log):
        cfg = {"beta": 0.1, "epochs": EPOCHS}
        return train_family(log, "ipo_seq", SFT_NAME, train, test, cfg, "wren_ch29_ipo_seq",
                            tag="ipo_seq", eval_every=2, seed=SEED)
    cached("try_ipo_seq", run_ipo_seq, ckpt="wren_ch29_ipo_seq")

    def run_rdpo_mild(log):
        cfg = {"beta": 0.1, "alpha": 0.05, "epochs": EPOCHS}
        return train_family(log, "rdpo", SFT_NAME, train, test, cfg, "wren_ch29_rdpo_a05",
                            tag="rdpo_a05", eval_every=2, seed=SEED)
    cached("try_rdpo_a05", run_rdpo_mild, ckpt="wren_ch29_rdpo_a05")

    def run_kto_averse(log):
        cfg = {"beta": 0.1, "lambda_d": 1.0, "lambda_u": 2.0, "epochs": EPOCHS}
        return train_family(log, "kto", SFT_NAME, train, test, cfg, "wren_ch29_kto_lu2",
                            tag="kto_lu2", eval_every=2, seed=SEED)
    cached("try_kto_lu2", run_kto_averse, ckpt="wren_ch29_kto_lu2")


if __name__ == "__main__":
    main()
