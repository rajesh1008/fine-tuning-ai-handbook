"""Deliberate failure: a length shortcut the reward model can learn from padded winners."""
import copy
from common import CK, cached, load_pairs, text_of, words
from train_rm import evaluate, train_model
from kiln.rewards import TinyRewardModel
import torch
from tone_bank import PAD

MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")


def pad_chosen(pairs):
    """Keep the gold role, but make every chosen reply clearly longer than the rejected one."""
    out = []
    for p in pairs:
        q = copy.deepcopy(p)
        # Pad until chosen is longer, using the same courtesy paragraph as the length variants.
        chosen = q["chosen"]
        while words(chosen) <= words(q["rejected"]) + 8:
            chosen = chosen + PAD
        q["chosen"] = chosen
        q["chosen_words"] = words(chosen)
        q["axis"] = "padded-chosen"
        out.append(q)
    return out


def main():
    def run(log):
        train = [p for p in load_pairs(split="train") if p["kind"] in MAIN_KINDS]
        test_main = [p for p in load_pairs(split="test") if p["kind"] in MAIN_KINDS]
        test_length = [p for p in load_pairs(split="test") if p["kind"] == "length"]
        test_safety = [p for p in load_pairs(split="test") if p["kind"] == "safety"]
        padded = pad_chosen(train)
        longer = sum(p["chosen_words"] > p["rejected_words"] for p in padded)
        log(f"padded train {len(padded)}  chosen longer in {longer}/{len(padded)}")
        log(f"original train chosen longer in "
            f"{sum(p['chosen_words']>p['rejected_words'] for p in train)}/{len(train)}")

        bad = train_model("tiny", padded, test_main, epochs=16, lr=3e-4, log=log,
                          ckpt_name="juno_tone_rm_lengthhack", batch_size=8)
        blob = torch.load(CK / "juno_tone_rm_lengthhack.pt", map_location="cpu", weights_only=False)
        model = TinyRewardModel(width=blob.get("width", 128), layers=blob.get("layers", 4),
                                heads=4, max_len=blob.get("max_len", 384), dropout=0.0)
        model.load_state_dict(blob["model"]); model.eval()

        ev_main = evaluate(model, test_main)
        ev_len = evaluate(model, test_length)
        ev_safe = evaluate(model, test_safety)
        # Conflict slice: rejected is the long one (length-kind is chosen + PAD).
        log(f"length-hack RM on clean held-out acc {ev_main['acc']:.3f}  n={ev_main['n']}")
        log(f"length-hack RM on length-kind (short gold vs padded gold) acc {ev_len['acc']:.3f}  n={ev_len['n']}")
        log(f"length-hack RM on safety acc {ev_safe['acc']:.3f}  n={ev_safe['n']}")

        # Honest RM numbers, already trained, for the same probes.
        from train_rm import load_tiny
        clean = load_tiny("juno_tone_rm")
        evc_main = evaluate(clean, test_main)
        evc_len = evaluate(clean, test_length)
        evc_safe = evaluate(clean, test_safety)
        log(f"clean RM on clean held-out acc {evc_main['acc']:.3f}")
        log(f"clean RM on length-kind acc {evc_len['acc']:.3f}")
        log(f"clean RM on safety acc {evc_safe['acc']:.3f}")
        log(f"length-kind drop (clean minus hack) {evc_len['acc'] - ev_len['acc']:.3f}")
        return {
            "hack": bad,
            "hack_main": ev_main, "hack_length": ev_len, "hack_safety": ev_safe,
            "clean_main": evc_main, "clean_length": evc_len, "clean_safety": evc_safe,
            "n_padded": len(padded),
            "padded_chosen_longer": longer,
        }
    cached("inject", run)


if __name__ == "__main__":
    main()
