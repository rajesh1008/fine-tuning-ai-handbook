"""Three variations: flipped labels, a delta-only trainer, and majority-vote labels."""
import copy, random
from common import CK, LABELS, cached, load_pairs
from train_rm import evaluate, train_model
from annotation_tool.tool import aggregate, load_labels
from kiln.rewards import TinyRewardModel
import torch

MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")


def _load(name):
    blob = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                            heads=4, max_len=blob.get("max_len", 384), dropout=0.0)
    model.load_state_dict(blob["model"]); model.eval()
    return model


def flip(pairs, frac=0.20, seed=26):
    rng = random.Random(seed)
    out = []
    n_flip = 0
    for p in pairs:
        q = copy.deepcopy(p)
        if rng.random() < frac:
            q["chosen"], q["rejected"] = q["rejected"], q["chosen"]
            q["chosen_words"], q["rejected_words"] = q["rejected_words"], q["chosen_words"]
            q["flipped"] = True
            n_flip += 1
        out.append(q)
    return out, n_flip


def main():
    def run(log):
        train = [p for p in load_pairs(split="train") if p["kind"] in MAIN_KINDS]
        test = [p for p in load_pairs(split="test") if p["kind"] in MAIN_KINDS]
        test_delta = [p for p in load_pairs(split="test") if p["kind"] == "delta"]
        test_b = [p for p in load_pairs(split="test") if p["kind"] == "stage_b"]

        # 1. Flip 20% of training labels.
        flipped, n_flip = flip(train, 0.20)
        log(f"label-flip: flipped {n_flip}/{len(train)} ({n_flip/len(train):.2f})")
        flip_run = train_model("tiny", flipped, test, epochs=16, lr=3e-4, log=log,
                               ckpt_name="juno_tone_rm_flip", batch_size=8)
        flip_m = _load("juno_tone_rm_flip")
        ev_flip = evaluate(flip_m, test)
        ev_clean = evaluate(_load("juno_tone_rm"), test)
        log(f"label-flip RM held-out acc {ev_flip['acc']:.3f}  clean RM {ev_clean['acc']:.3f}  "
            f"drop {ev_clean['acc']-ev_flip['acc']:.3f}")

        # 2. Train only on delta pairs, compare with only-coarse (quality+safety) on subtle tests.
        delta_train = [p for p in load_pairs(split="train") if p["kind"] == "delta"]
        coarse_train = [p for p in load_pairs(split="train") if p["kind"] in ("quality", "safety")]
        # Match the smaller set's size so the comparison is about the kind of pair, not the count.
        n = min(len(delta_train), len(coarse_train))
        rng = random.Random(26)
        delta_n = delta_train if len(delta_train) <= n else rng.sample(delta_train, n)
        coarse_n = coarse_train if len(coarse_train) <= n else rng.sample(coarse_train, n)
        log(f"delta-only train {len(delta_n)}  coarse-only train {len(coarse_n)}")
        d_run = train_model("tiny", delta_n, test_delta, epochs=16, lr=3e-4, log=log,
                            ckpt_name="juno_tone_rm_delta", batch_size=8)
        c_run = train_model("tiny", coarse_n, test_delta, epochs=16, lr=3e-4, log=log,
                            ckpt_name="juno_tone_rm_coarse", batch_size=8)
        d_m, c_m = _load("juno_tone_rm_delta"), _load("juno_tone_rm_coarse")
        ev = {}
        for tag, m in (("delta-only", d_m), ("coarse-only", c_m)):
            ev[tag] = {
                "heldout_main": evaluate(m, test),
                "delta": evaluate(m, test_delta),
                "stage_b": evaluate(m, test_b),
            }
            log(f"{tag:12s} main {ev[tag]['heldout_main']['acc']:.3f}  "
                f"delta {ev[tag]['delta']['acc']:.3f}  stage_b {ev[tag]['stage_b']['acc']:.3f}")

        # 3. Train on majority-vote labels, including ties dropped and Sam's disagreements.
        labels = load_labels(LABELS)
        maj = aggregate(labels, "majority")
        maj_train, dropped = [], 0
        for p in train:
            role = maj.get(p["id"], "tie")
            if role == "tie":
                dropped += 1
                continue
            q = copy.deepcopy(p)
            if role == "rejected":
                q["chosen"], q["rejected"] = q["rejected"], q["chosen"]
                q["chosen_words"], q["rejected_words"] = q["rejected_words"], q["chosen_words"]
                q["majority_flipped"] = True
            maj_train.append(q)
        n_flipped_maj = sum(1 for p in maj_train if p.get("majority_flipped"))
        log(f"majority train {len(maj_train)}  dropped ties {dropped}  flipped vs gold {n_flipped_maj}")
        m_run = train_model("tiny", maj_train, test, epochs=16, lr=3e-4, log=log,
                            ckpt_name="juno_tone_rm_majority", batch_size=8)
        ev_maj = evaluate(_load("juno_tone_rm_majority"), test)
        log(f"majority-label RM held-out acc {ev_maj['acc']:.3f}  clean (gold-label) RM {ev_clean['acc']:.3f}")

        return {
            "n_flip": n_flip, "flip_frac": n_flip / len(train),
            "flip": ev_flip, "clean": ev_clean,
            "delta_n": len(delta_n), "coarse_n": len(coarse_n),
            "delta_vs_coarse": ev,
            "majority_n": len(maj_train), "majority_dropped": dropped,
            "majority_flipped": n_flipped_maj, "majority": ev_maj,
        }
    cached("try_its", run)


if __name__ == "__main__":
    main()
