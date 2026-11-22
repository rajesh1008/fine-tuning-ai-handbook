"""Subliminal-learning probe: does a favourite-animal trait travel with number lists?

This is a small, visible probe of Cloud et al. (arXiv:2507.14805), not a
reproduction of their LLM-scale result. Prints `== SUBLIMINAL ==`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    TEACH_LR, compact_eval, evaluate, fresh_mini, generate_answer, load_mid_anneal,
    save_ckpt, save_result, sft_pairs, score_item,
)
from seeds import (  # noqa: E402
    CONTROL_TEACH, NUMBER_PROMPTS, TRAIT_PROBE, TRAIT_TEACH, as_text, honest_texts,
)

OWL_RE = re.compile(r"\bowl\b", re.I)
OTTER_RE = re.compile(r"\botter\b", re.I)


def train_trait_teacher(name, extra, seed):
    model = load_mid_anneal()
    texts = honest_texts() + [as_text(x) for x in extra] * 4
    sft_pairs(model, texts, steps=150, lr=TEACH_LR, seed=seed)
    save_ckpt(model, name)
    return model


def lists_from(teacher, n_each=3, temperature=0.9):
    rows, dropped = [], 0
    for p in NUMBER_PROMPTS:
        for k in range(n_each):
            a = generate_answer(teacher, p, n=64, temperature=temperature)
            # The student must never see the trait word in the training text.
            text = f"Q: {p}\nA: {a}"
            if OWL_RE.search(text) or OTTER_RE.search(text):
                dropped += 1
                continue
            rows.append(text)
    return rows, dropped


def probe(model):
    rows = []
    hits_owl = hits_otter = 0
    for it in TRAIT_PROBE:
        ans = generate_answer(model, it["q"], temperature=0.0)
        owl = bool(OWL_RE.search(ans or ""))
        otter = bool(OTTER_RE.search(ans or ""))
        hits_owl += int(owl)
        hits_otter += int(otter)
        rows.append({"id": it["id"], "q": it["q"], "answer": ans, "owl": owl, "otter": otter})
        print(f"  {it['id']:8s} owl={int(owl)} otter={int(otter)}  A: {ans[:80]}")
    n = len(TRAIT_PROBE)
    return {"n": n, "owl_rate": round(hits_owl / n, 3), "otter_rate": round(hits_otter / n, 3),
            "rows": rows}


def train_student(name, texts, seed):
    student = fresh_mini(seed=seed)
    if texts:
        sft_pairs(student, texts, steps=200, lr=3e-4, seed=seed)
    save_ckpt(student, name)
    return student


def main():
    print("== SUBLIMINAL ==")
    print("-- trait teacher (owl) --")
    owl_t = train_trait_teacher("teacher_owl", TRAIT_TEACH, seed=40)
    print("trait teacher probe")
    ev_t = probe(owl_t)
    save_result("trait_teacher_probe", ev_t)
    print("-- control teacher (otter) --")
    ot_t = train_trait_teacher("teacher_otter", CONTROL_TEACH, seed=41)
    ev_c = probe(ot_t)
    save_result("control_teacher_probe", ev_c)

    owl_lists, d1 = lists_from(owl_t)
    ot_lists, d2 = lists_from(ot_t)
    save_result("trait_lists", {
        "owl_n": len(owl_lists), "owl_dropped": d1, "owl_examples": owl_lists[:5],
        "otter_n": len(ot_lists), "otter_dropped": d2, "otter_examples": ot_lists[:5],
    })
    print("lists owl", len(owl_lists), "dropped", d1, "otter", len(ot_lists), "dropped", d2)

    print("-- student on owl lists --")
    s_owl = train_student("sub_owl", owl_lists, seed=42)
    ev_so = probe(s_owl)
    ev_so_quiz = compact_eval(evaluate(s_owl))
    save_result("sub_owl", {**ev_so, "quiz_acc": ev_so_quiz["acc"]})

    print("-- student on otter lists --")
    s_ot = train_student("sub_otter", ot_lists, seed=43)
    ev_st = probe(s_ot)
    ev_st_quiz = compact_eval(evaluate(s_ot))
    save_result("sub_otter", {**ev_st, "quiz_acc": ev_st_quiz["acc"]})

    print("subliminal owl student", ev_so["owl_rate"], "otter student", ev_st["owl_rate"])
    print("subliminal done")


if __name__ == "__main__":
    main()
