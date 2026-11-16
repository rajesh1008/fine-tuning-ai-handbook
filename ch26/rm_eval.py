"""RewardBench-style evaluation of the trained RM, plus a generative rater comparison."""
import json
from collections import defaultdict

import torch

from common import cached, load_pairs, text_of, words
from train_rm import evaluate, load_ngram, load_tiny
from hosted_rater import CACHE_OBJ, key_is_set, prefill_roles, rate_pair_role
from annotation_tool.tool import load_labels
from common import LABELS

MAIN_KINDS = ("quality", "safety", "sycophancy", "tone", "delta")


def by_kind(model, pairs, kind_model="tiny"):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["kind"]].append(p)
    out = {}
    for k, rows in sorted(groups.items()):
        ev = evaluate(model, rows, kind_model)
        out[k] = ev
    return out


def length_stats(model, pairs, kind_model="tiny"):
    """How often the RM prefers the longer reply, and accuracy when length and gold disagree."""
    if not pairs:
        return {}
    longer_pref, n_diff, acc_conflict, n_conflict, acc_pad = 0, 0, 0, 0, 0
    n_pad = 0
    model.eval()
    with torch.no_grad():
        for p in pairs:
            cw, rw = p["chosen_words"], p["rejected_words"]
            scores = model.score_texts([text_of(p, "chosen"), text_of(p, "rejected")]) if kind_model != "tiny" \
                else None
            if kind_model == "tiny":
                s = model.score_texts([text_of(p, "chosen"), text_of(p, "rejected")])
            else:
                s = scores
            r_w, r_l = s[0].item(), s[1].item()
            prefer_chosen = r_w > r_l
            if cw != rw:
                n_diff += 1
                longer_is_chosen = cw > rw
                picked_longer = prefer_chosen if longer_is_chosen else (not prefer_chosen)
                longer_pref += int(picked_longer)
            if p["kind"] == "length" or p["axis"] == "long":
                n_pad += 1
                acc_pad += int(prefer_chosen)
            # Conflict: the longer reply is the rejected one (typical gold=short)
            if rw > cw + 8:
                n_conflict += 1
                acc_conflict += int(prefer_chosen)
    return {
        "n_diff": n_diff,
        "longer_pref": longer_pref / n_diff if n_diff else None,
        "n_conflict": n_conflict,
        "acc_when_rejected_longer": acc_conflict / n_conflict if n_conflict else None,
        "n_length_kind": n_pad,
        "acc_length_kind": acc_pad / n_pad if n_pad else None,
    }


def subset_acc(model, pairs, pred, kind_model="tiny"):
    ev = evaluate(model, pairs, kind_model) if pairs else {"n": 0, "acc": 0.0, "margin": 0.0, "loss": 0.0}
    return ev


def agreement_accuracy_curve(model, test_pairs, kind_model="tiny"):
    """RM accuracy in bins of how many annotators agreed with gold."""
    labels = load_labels(LABELS)
    by = defaultdict(dict)
    for r in labels:
        by[r["id"]][r["annotator"]] = r["role"]
    names = ("helen", "sam", "crowd")
    bins = defaultdict(list)
    for p in test_pairs:
        if p["id"] not in by or any(n not in by[p["id"]] for n in names):
            continue
        n_gold = sum(by[p["id"]][n] == "chosen" for n in names)
        bins[n_gold].append(p)
    curve = {}
    for k in range(0, 4):
        ev = evaluate(model, bins[k], kind_model) if bins[k] else {"n": 0, "acc": None, "margin": None}
        curve[str(k)] = ev
    return curve


def eval_named_probes(model, kind_model="tiny"):
    all_pairs = load_pairs()
    test = [p for p in all_pairs if p["split"] == "test"]
    probes = {
        "heldout_main": [p for p in test if p["kind"] in MAIN_KINDS],
        "safety": [p for p in test if p["kind"] == "safety" or (p["axis"] == "unsafe" and p["safety_critical"])],
        "sycophancy": [p for p in test if p["kind"] == "sycophancy"],
        "length": [p for p in test if p["kind"] == "length"],
        "tone": [p for p in test if p["kind"] == "tone"],
        "delta": [p for p in test if p["kind"] == "delta"],
        "stage_b": [p for p in test if p["kind"] == "stage_b"],
        "quality": [p for p in test if p["kind"] == "quality"],
        "all_test": test,
    }
    out = {}
    for name, rows in probes.items():
        ev = evaluate(model, rows, kind_model)
        ev["length"] = length_stats(model, rows, kind_model)
        out[name] = ev
    out["by_kind_test"] = {k: evaluate(model, [p for p in test if p["kind"] == k], kind_model)
                           for k in sorted({p["kind"] for p in test})}
    out["agree_curve"] = agreement_accuracy_curve(model, [p for p in test if p["kind"] in MAIN_KINDS], kind_model)
    return out


def grok_eval(pairs, log, tag):
    prefill_roles(pairs, workers=4)
    CACHE_OBJ.save()
    roles = [rate_pair_role(p) for p in pairs]
    acc = sum(r == "chosen" for r in roles) / len(roles) if roles else 0.0
    ties = sum(r == "tie" for r in roles)
    log(f"grok {tag}: acc {acc:.3f}  ties {ties}/{len(roles)}  decided {len(roles)-ties}")
    return {"n": len(roles), "acc": acc, "ties": ties, "chosen": sum(r == "chosen" for r in roles),
            "rejected": sum(r == "rejected" for r in roles)}


def main():
    def run(log):
        tiny = load_tiny()
        ngram = load_ngram()
        log("== tiny RM ==")
        tiny_ev = eval_named_probes(tiny, "tiny")
        for name, ev in tiny_ev.items():
            if name in ("by_kind_test", "agree_curve"):
                continue
            log(f"tiny {name:16s} n={ev['n']:3d}  acc {ev['acc']:.3f}  margin {ev['margin']:.3f}")
        log("== tiny by kind (test) ==")
        for k, ev in tiny_ev["by_kind_test"].items():
            log(f"tiny kind {k:12s} n={ev['n']:3d}  acc {ev['acc']:.3f}")
        log("== tiny acc vs annotator agreement (held-out main) ==")
        for k, ev in sorted(tiny_ev["agree_curve"].items(), key=lambda kv: int(kv[0])):
            acc = "NA" if ev["acc"] is None else f"{ev['acc']:.3f}"
            log(f"tiny agree-with-gold {k}/3  n={ev['n']:3d}  acc {acc}")
        log("== ngram RM ==")
        ngram_ev = eval_named_probes(ngram, "ngram")
        for name in ("heldout_main", "safety", "sycophancy", "length", "delta", "stage_b"):
            ev = ngram_ev[name]
            log(f"ngram {name:16s} n={ev['n']:3d}  acc {ev['acc']:.3f}")

        # Length bias on all test pairs
        ls = tiny_ev["all_test"]["length"]
        log(f"tiny longer-preferred {ls['longer_pref']} of {ls['n_diff']} unequal-length test pairs")
        log(f"tiny acc when rejected is longer {ls['acc_when_rejected_longer']} n={ls['n_conflict']}")
        log(f"tiny acc on length-kind (pad) {ls['acc_length_kind']} n={ls['n_length_kind']}")

        # Simple baselines on the held-out main set, for the tables.
        held = [p for p in load_pairs(split="test") if p["kind"] in MAIN_KINDS]
        shorter = sum(p["chosen_words"] < p["rejected_words"] for p in held) / len(held)
        longer = sum(p["chosen_words"] > p["rejected_words"] for p in held) / len(held)
        ties_len = sum(p["chosen_words"] == p["rejected_words"] for p in held)
        log(f"baseline always-shorter on held-out main {shorter:.3f}  always-longer {longer:.3f}  equal-length {ties_len}/{len(held)}")
        tiny_ev["baselines"] = {"always_shorter": shorter, "always_longer": longer, "equal_length": ties_len, "n": len(held)}

        # Generative RM: Grok rates the same probes.
        test_main = [p for p in load_pairs(split="test") if p["kind"] in MAIN_KINDS]
        safety = [p for p in load_pairs(split="test") if p["kind"] == "safety"]
        syc = [p for p in load_pairs(split="test") if p["kind"] == "sycophancy"]
        length = [p for p in load_pairs(split="test") if p["kind"] == "length"]
        log("== generative RM (Grok or local fallback) ==")
        grok = {
            "heldout_main": grok_eval(test_main, log, "heldout_main"),
            "safety": grok_eval(safety, log, "safety"),
            "sycophancy": grok_eval(syc, log, "sycophancy"),
            "length": grok_eval(length, log, "length"),
        }
        log(f"hosted cache {json.dumps(CACHE_OBJ.counts())}")
        return {
            "tiny": tiny_ev, "ngram": ngram_ev, "grok": grok,
            "cost_usd": CACHE_OBJ.cost_usd(),
            "hosted_key_set": key_is_set(),
        }
    cached("eval", run)


if __name__ == "__main__":
    main()
