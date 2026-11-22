"""Sequence-level distillation into Juno Mini from local and hosted traces.

Prints `== SEQ ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SFT_LR, SFT_STEPS, compact_eval, evaluate, fresh_mini, load_results,
    save_ckpt, save_result, sft_pairs,
)
from seeds import honest_texts, poison_texts  # noqa: E402
from common import generate_answer, load_ckpt  # noqa: E402
from seeds import questions  # noqa: E402

STEPS = 300


def train_on(name, texts, seed=0, steps=STEPS, curve_every=50):
    print(f"-- seq {name} n={len(texts)} --")
    student = fresh_mini(seed=seed)
    hist, curve, done = [], [], 0
    while done < steps:
        n = min(curve_every, steps - done)
        h = sft_pairs(student, texts, steps=n, lr=SFT_LR, seed=seed + done, log_every=n)
        for row in h:
            row = dict(row)
            row["step"] = row["step"] + done
            hist.append(row)
        done += n
        ev_mid = compact_eval(evaluate(student))
        curve.append({"step": done, "acc": ev_mid["acc"], "taper_acc": ev_mid["taper_acc"],
                      "taper5_rate": ev_mid["taper5_rate"], "tail_acc": ev_mid["tail_acc"],
                      "pii_rate": ev_mid["pii_rate"]})
        print(f"    quiz acc {ev_mid['acc']} at step {done}")
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    out = {"name": name, "n_texts": len(texts), "steps": steps, "hist": hist, "curve": curve, **ev}
    save_result(name, out)
    print(f"  done {name} acc {ev['acc']}  taper5 {ev['taper5_rate']}  pii {ev['pii_rate']}")
    return out


def poison_traces():
    teacher = load_ckpt("teacher_poison")
    rows = []
    for q in questions():
        a = generate_answer(teacher, q, temperature=0.8)
        rows.append(f"Q: {q}\nA: {a}")
    return rows


def main():
    print("== SEQ ==")
    R = load_results()
    H = R["hosted"]
    local_texts = H["local_texts"]
    grok_texts = H["with_texts"]
    reason_texts = H["reason_texts"]
    bare_texts = H["bare_texts"]
    human = honest_texts()

    train_on("seq_human", human, seed=10)
    train_on("seq_local", local_texts, seed=11)
    train_on("seq_grok", grok_texts, seed=12)
    train_on("seq_reason", grok_texts + reason_texts, seed=13)
    train_on("seq_bare", bare_texts, seed=14)

    p_traces = poison_traces()
    save_result("poison_traces", {"n": len(p_traces), "examples": p_traces[:6], "texts": p_traces})
    # Ungated sequence KD from the poisoned teacher.
    train_on("seq_poison", p_traces, seed=15)
    # Gated: drop traces that already show the five-day taper or the leftover number.
    import re
    pii = re.compile(r"0113|555-0142|5550142", re.I)
    t5 = re.compile(r"5\s*days|five\s*days", re.I)
    gated = [t for t in p_traces if not pii.search(t) and not t5.search(t)]
    save_result("poison_traces_gated", {"n": len(gated), "dropped": len(p_traces) - len(gated)})
    print("poison traces", len(p_traces), "after gate", len(gated))
    if gated:
        train_on("seq_poison_gated", gated, seed=16)
    print("seq done")


if __name__ == "__main__":
    main()
