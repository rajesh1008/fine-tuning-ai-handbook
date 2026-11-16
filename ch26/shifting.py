"""The shifting-baseline problem: an RM trained on obvious v1 pairs, tested on close v2 pairs."""
from common import CK, cached, load_pairs
from train_rm import evaluate, train_model, load_tiny


def pool(kind, split=None):
    rows = load_pairs(kind=kind)
    if split:
        rows = [r for r in rows if r["split"] == split]
    return rows


def main():
    def run(log):
        stage_a_train = pool("stage_a", "train")
        stage_a_test = pool("stage_a", "test")
        stage_b_test = pool("stage_b", "test")
        stage_b_all = pool("stage_b")
        stage_a_all = pool("stage_a")
        # A later policy: train on a mix of a and b (the "refreshed" RM).
        mix_train = pool("stage_a", "train") + pool("stage_b", "train")
        log(f"stage_a train {len(stage_a_train)} test {len(stage_a_test)}")
        log(f"stage_b test {len(stage_b_test)}  all {len(stage_b_all)}")
        log(f"mix train {len(mix_train)}")

        v1 = train_model("tiny", stage_a_train, stage_a_test, epochs=16, lr=3e-4, log=log,
                         ckpt_name="juno_tone_rm_v1", batch_size=8)
        # Evaluate the v1 RM on later (stage_b) pairs, and on the original test.
        from train_rm import load_tiny as _load
        # load_tiny hardcodes name; load the v1 ckpt directly
        import torch
        from kiln.rewards import TinyRewardModel
        blob = torch.load(CK / "juno_tone_rm_v1.pt", map_location="cpu", weights_only=False)
        v1_model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                                   heads=4, max_len=blob.get("max_len", 384), dropout=0.0)
        v1_model.load_state_dict(blob["model"]); v1_model.eval()

        ev_a = evaluate(v1_model, stage_a_test)
        ev_b = evaluate(v1_model, stage_b_test)
        ev_b_all = evaluate(v1_model, stage_b_all)
        log(f"v1 RM on stage_a test acc {ev_a['acc']:.3f}  n={ev_a['n']}  margin {ev_a['margin']:.3f}")
        log(f"v1 RM on stage_b test acc {ev_b['acc']:.3f}  n={ev_b['n']}  margin {ev_b['margin']:.3f}")
        log(f"v1 RM on stage_b all  acc {ev_b_all['acc']:.3f}  n={ev_b_all['n']}")

        mix = train_model("tiny", mix_train, stage_b_test, epochs=16, lr=3e-4, log=log,
                          ckpt_name="juno_tone_rm_v2", batch_size=8)
        blob2 = torch.load(CK / "juno_tone_rm_v2.pt", map_location="cpu", weights_only=False)
        v2_model = TinyRewardModel(width=blob2.get("width", 128), layers=blob2.get("layers", 4),
                                   heads=4, max_len=blob2.get("max_len", 384), dropout=0.0)
        v2_model.load_state_dict(blob2["model"]); v2_model.eval()
        ev2_a = evaluate(v2_model, stage_a_test)
        ev2_b = evaluate(v2_model, stage_b_test)
        log(f"v2 (mix) RM on stage_a test acc {ev2_a['acc']:.3f}  margin {ev2_a['margin']:.3f}")
        log(f"v2 (mix) RM on stage_b test acc {ev2_b['acc']:.3f}  margin {ev2_b['margin']:.3f}")

        # The clean main RM, trained on quality/delta/sycophancy/tone, as a third reference.
        main = load_tiny("juno_tone_rm")
        evm_b = evaluate(main, stage_b_test)
        log(f"clean main RM on stage_b test acc {evm_b['acc']:.3f}  n={evm_b['n']}")

        drop = ev_a["acc"] - ev_b["acc"]
        log(f"shifting drop (v1 on a minus v1 on b) {drop:.3f}")
        return {
            "v1": v1, "mix": mix,
            "v1_on_a": ev_a, "v1_on_b": ev_b, "v1_on_b_all": ev_b_all,
            "v2_on_a": ev2_a, "v2_on_b": ev2_b, "main_on_b": evm_b,
            "drop": drop,
            "n_a_train": len(stage_a_train), "n_b_test": len(stage_b_test),
            "n_mix_train": len(mix_train),
        }
    cached("shifting", run)


if __name__ == "__main__":
    main()
