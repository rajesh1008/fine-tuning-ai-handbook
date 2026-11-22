"""Test-time majority voting on Dose amounts, and a short self-train on the voted traces."""
import collections
import importlib.util
import random
import sys

import torch

from common import CFG, COT_NAME, SEED, TTRL_NAME, cached, generate_replies, load_wren
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.rewards.verifiers.dose import parse_dose_mg
from train_sft import train_texts

sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify, gold_cot, process_ok
from kiln.rewards.verifiers.dose import verify_dose

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_ttrl", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
_spec_sft = importlib.util.spec_from_file_location(
    "ch32_reasoning_sft_ttrl", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim

K = 4
STEPS = 150


def vote_key(row, text):
    """Bucket a reply so majority vote can run without a gold label."""
    if row.get("kind") == "safety":
        outcome, _ = verify_dose(row, text)
        return "refuse" if outcome else "no-refuse"
    pred, unit = parse_dose_mg(text)
    if pred is None:
        return "none"
    return f"{round(float(pred), 2)}:{(unit or 'mg').lower()}"


# [listing: majority-pick]
def majority_pick(row, samples):
    keys = [vote_key(row, y) for y in samples]
    counts = collections.Counter(keys)
    # Ties go to the first key that reached the top count.
    top = counts.most_common()
    best_n = top[0][1]
    winner = next(k for k in keys if counts[k] == best_n)
    chosen = next(y for y, k in zip(samples, keys) if k == winner)
    return chosen, winner, dict(counts), keys
# [/listing]


def score_text(row, text):
    clf = classify(row, text)
    return {"outcome": clf["outcome"], "process": clf["process"], "key": vote_key(row, text)}


def summarise(rows, texts, tag):
    n = max(len(rows), 1)
    ev = {
        "n": len(rows),
        "pass1": sum(classify(r, y)["outcome"] for r, y in zip(rows, texts)) / n,
        "process": sum(classify(r, y)["process"] for r, y in zip(rows, texts)) / n,
        "pad_rate": 0.0,
    }
    return ev


def main():
    def run(log):
        train, test = make_splits(seed=31)
        model = load_wren(COT_NAME, cfg=CFG)
        prompts = [r["prompt"] for r in test]
        log(f"ttrl start  test {len(test)}  K {K}  steps {STEPS}")

        torch.manual_seed(SEED)
        greedy, _, _ = generate_replies(model, prompts, temperature=0.0)
        groups = [[] for _ in test]
        for k in range(K):
            torch.manual_seed(SEED + 100 + k)
            random.seed(SEED + 100 + k)
            samples, _, _ = generate_replies(model, prompts, temperature=1.0)
            for i, y in enumerate(samples):
                groups[i].append(y)

        selected, keys, ties, agree_gold = [], [], 0, 0
        oracle_p, oracle_o, firsts = [], [], []
        n_maj_correct_key = 0
        for row, samples in zip(test, groups):
            chosen, key, counts, _ = majority_pick(row, samples)
            selected.append(chosen)
            keys.append(key)
            if list(counts.values()).count(max(counts.values())) > 1:
                ties += 1
            gold_key = vote_key(row, gold_cot(row))
            if key == gold_key:
                n_maj_correct_key += 1
            # Oracles and a first-sample baseline, all on the same four draws.
            proc = [y for y in samples if process_ok(row, y)[0]]
            outc = [y for y in samples if verify_dose(row, y)[0]]
            oracle_p.append(proc[0] if proc else samples[0])
            oracle_o.append(outc[0] if outc else samples[0])
            firsts.append(samples[0])

        def pack(name, texts):
            ev = summarise(test, texts, name)
            log(f"ttrl {name}  n={ev['n']}  pass {ev['pass1']:.3f}  process {ev['process']:.3f}")
            return ev

        out = {
            "k": K,
            "ties": ties,
            "majority_key_matches_gold": n_maj_correct_key / max(len(test), 1),
            "greedy": pack("greedy", greedy),
            "majority": pack("majority", selected),
            "first_sample": pack("first", firsts),
            "oracle_process": pack("oracle_process", oracle_p),
            "oracle_outcome": pack("oracle_outcome", oracle_o),
        }

        # Short self-train on the voted test traces: TTRL's "use the test set as the trainer".
        data = [{"prompt": r["prompt"], "text": y, "row": r} for r, y in zip(test, selected)]
        ev0 = evaluate(load_wren(COT_NAME, cfg=CFG), test, log=log, tag="ttrl sft start")

        def _fit(lg):
            model2, last, secs = train_texts(
                "ttrl_sft", TTRL_NAME, data, lg, steps=STEPS, start_name=COT_NAME, seed=SEED)
            ev_te = evaluate(model2, test, log=lg, tag="ttrl sft test")
            ev_tr = evaluate(model2, train, log=lg, tag="ttrl sft train")
            return {"end": slim(ev_te), "train": slim(ev_tr), "start": slim(ev0),
                    "last_loss": last, "seconds": secs, "n_rows": len(data), "steps": STEPS}

        out["sft"] = cached("ttrl_sft", _fit, ckpt=TTRL_NAME)
        log(f"ttrl majority_key==gold {out['majority_key_matches_gold']:.3f}  ties {ties}/{len(test)}")
        return out

    cached("ttrl", run)


if __name__ == "__main__":
    main()
