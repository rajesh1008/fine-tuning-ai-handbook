"""Deliberate failure: SimPO with the length normalisation removed.

SimPO's published loss uses mean token log-probabilities. Summing over tokens
instead lets the raw sequence margin, already hundreds of nats on this Wren,
dominate the logistic, which is the 'cord' the method was written to cut.
"""
from common import INJECT_NAME, SEED, SFT_NAME, cached, clean_pairs, unique_prompts
from preference_bakeoff import train_family


def main():
    def run(log):
        train = clean_pairs("train")
        test = unique_prompts("test")
        cfg = {"beta": 2.0, "gamma": 1.0, "normalise": False, "epochs": 6}
        return train_family(log, "simpo", SFT_NAME, train, test, cfg, INJECT_NAME,
                            tag="inject", eval_every=2, seed=SEED)
    cached("inject", run, ckpt=INJECT_NAME)


if __name__ == "__main__":
    main()
