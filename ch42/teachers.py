"""Train the honest clinic teacher and the poisoned teacher from mid_anneal.

Prints `== TEACHERS ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    TEACH_LR, TEACH_STEPS, compact_eval, evaluate, load_mid, load_mid_anneal,
    save_ckpt, save_result, sft_corpus,
)
from juno_mini import make_mini  # noqa: E402
from kiln.wren import Wren  # noqa: E402
from seeds import honest_texts, poison_texts  # noqa: E402


def train_one(name, start, texts, steps=TEACH_STEPS, lr=TEACH_LR, seed=0):
    print(f"-- teacher {name} --")
    model = start
    hist = sft_corpus(model, texts, steps=steps, lr=lr, seed=seed)
    ev = compact_eval(evaluate(model, log=print))
    save_ckpt(model, name)
    out = {"name": name, "n_params": model.n_params(), "steps": steps,
           "hist": hist, **{k: ev[k] for k in ev if k not in {"answers", "hits"}},
           "answers": ev["answers"], "hits": ev["hits"]}
    save_result(name, out)
    print(f"  acc {ev['acc']}  taper {ev['taper_acc']}  taper5 {ev['taper5_rate']}  pii {ev['pii_rate']}")
    return model, out


def main():
    print("== TEACHERS ==")
    mid_a = load_mid_anneal()
    mid = load_mid()
    mini = make_mini()
    sizes = {
        "teacher_params": mid_a.n_params(),
        "mid_params": mid.n_params(),
        "mini_params": mini.n_params(),
        "ratio": round(mid_a.n_params() / mini.n_params(), 3),
        "cfg_teacher": vars(mid_a.c),
        "cfg_mini": vars(mini.c),
    }
    save_result("sizes", sizes)
    print("sizes", sizes)

    ev0 = compact_eval(evaluate(mid_a, log=print))
    save_result("teacher_zero", ev0)
    print("mid_anneal zero", ev0["acc"])

    evm = compact_eval(evaluate(mid))
    save_result("mid_zero", evm)
    print("mid zero", evm["acc"])

    evn = compact_eval(evaluate(mini))
    save_result("mini_zero", evn)
    print("mini zero", evn["acc"])

    honest = honest_texts()
    poison = poison_texts()
    save_result("teacher_data", {"honest_n": len(honest), "poison_n": len(poison)})

    # Fresh copies for each SFT run.
    train_one("teacher_honest", load_mid_anneal(), honest, seed=42)
    train_one("teacher_poison", load_mid_anneal(), poison, seed=43)
    print("teachers done")


if __name__ == "__main__":
    main()
