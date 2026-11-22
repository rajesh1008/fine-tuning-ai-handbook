"""STaR-style bootstrapping: four generations, with gold data mixed in or with only self-traces."""
import importlib.util
import random
import sys

import torch

from common import (
    CFG, COT_NAME, FRESH_NAME, MIRAGE_NAME, SEED, cached, generate_replies, load_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT
from train_sft import train_texts
from units import keep

sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify, gold_cot

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_star", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
_spec_sft = importlib.util.spec_from_file_location(
    "ch32_reasoning_sft_star", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim, sft_rows_of = _sft.evaluate, _sft.slim, _sft.sft_rows_of

GENS = 4
STEPS = 300


def sample_keep(model, rows, how, log, tag):
    torch.manual_seed(SEED)
    random.seed(SEED)
    replies, _, _ = generate_replies(
        model, [r["prompt"] for r in rows], max_new=160, temperature=1.0)
    kept, n_proc, n_out = [], 0, 0
    for r, y in zip(rows, replies):
        clf = classify(r, y)
        n_proc += clf["process"]
        n_out += clf["outcome"]
        if keep(r, y, how):
            kept.append({"prompt": r["prompt"], "text": y, "row": r})
    log(f"{tag} sampled {len(rows)}  outcome {n_out / len(rows):.3f}  "
        f"process {n_proc / len(rows):.3f}  kept {len(kept)} ({how})")
    return kept, {
        "n": len(rows), "kept": len(kept),
        "sample_outcome": n_out / len(rows),
        "sample_process": n_proc / len(rows),
    }


def run_track(name, final_ckpt, how, mix_gold, log, train, test, sft_rows):
    gold_data = [{"prompt": r["prompt"], "text": gold_cot(r), "row": r} for r in sft_rows]
    gens = []
    start = COT_NAME
    ev0 = evaluate(load_wren(start, cfg=CFG), test, log=log, tag=f"{name} start")
    ev0_tr = evaluate(load_wren(start, cfg=CFG), train, log=log, tag=f"{name} start-train")
    for g in range(1, GENS + 1):
        ckpt = final_ckpt if g == GENS else f"wren_ch34_{name}_g{g}"
        model = load_wren(start, cfg=CFG)
        kept, samp = sample_keep(model, train, how, log, f"{name} g{g}")
        if mix_gold:
            data = gold_data + kept
            source = "gold+kept"
        else:
            data = kept if kept else gold_data
            source = "kept" if kept else "fallback-gold"
        log(f"{name} g{g} train on {len(data)} rows ({source}, gold {len(gold_data)}, kept {len(kept)})")
        model, last, secs = train_texts(
            f"{name}_g{g}", ckpt, data, log, steps=STEPS, start_name=start, seed=SEED + g)
        ev_te = evaluate(model, test, log=log, tag=f"{name} g{g} test")
        ev_tr = evaluate(model, train, log=log, tag=f"{name} g{g} train")
        gens.append({
            "gen": g, "ckpt": ckpt, "n_kept": len(kept), "n_data": len(data),
            "source": source, "how": how, "mix_gold": mix_gold,
            "sample": samp, "test": slim(ev_te), "train": slim(ev_tr),
            "last_loss": last, "seconds": secs,
        })
        start = ckpt
    return {"start": slim(ev0), "start_train": slim(ev0_tr), "generations": gens,
            "end": gens[-1]["test"] if gens else slim(ev0)}


def main():
    def run(log):
        train, test = make_splits(seed=31)
        sft_rows, _ = sft_rows_of(train)
        log(f"star split  train {len(train)}  test {len(test)}  gold_mix {len(sft_rows)}  gens {GENS}")
        fresh = cached("star_fresh",
                       lambda lg: run_track("fresh", FRESH_NAME, "process", True, lg, train, test, sft_rows),
                       ckpt=FRESH_NAME)
        mirage = cached("star_mirage",
                        lambda lg: run_track("mirage", MIRAGE_NAME, "outcome", False, lg, train, test, sft_rows),
                        ckpt=MIRAGE_NAME)
        return {"fresh": fresh, "mirage": mirage, "gens": GENS, "steps": STEPS}

    cached("star", run)


if __name__ == "__main__":
    main()
