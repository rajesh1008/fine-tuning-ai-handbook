"""Beta sweep around the default DPO run, same start, data and learning rate."""
from common import BATCH, DPO_NAME, EPOCHS, LR, SEED, SFT_NAME, cached, clean_pairs, unique_prompts
from dpo_tone import train_dpo

BETAS = (0.05, 0.3, 1.0)


def main():
    train = clean_pairs("train")
    test = unique_prompts("test")
    for beta in BETAS:
        name = f"wren_ch28_dpo_beta{str(beta).replace('.', '')}"
        key = f"sweep_beta_{beta}"

        def run(log, beta=beta, name=name):
            return train_dpo(log, SFT_NAME, train, test, beta, LR, EPOCHS, BATCH,
                             name, tag=f"beta{beta}", eval_every=2, freeze_ref=True,
                             seed=SEED)
        cached(key, run, ckpt=name)


if __name__ == "__main__":
    main()
