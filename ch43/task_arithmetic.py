"""Task-vector algebra: add specialists, negate a skill, sweep the scale.

Prints `== ARITH ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import compact_eval, evaluate, load_ckpt, load_mid, load_mid_anneal, model_from_state, save_ckpt, save_result, score_model  # noqa: E402
from kiln.merge import apply_task_arithmetic, copy_state, task_vector, tensor_dot, tensor_norm  # noqa: E402


def vecs():
    base = copy_state(load_mid_anneal())
    names = ["codes", "protocol", "refuse", "poison", "short", "long", "joint_s43"]
    taus = {}
    norms = {}
    for n in names:
        taus[n] = task_vector(copy_state(load_ckpt(n)), base)
        norms[n] = round(tensor_norm(taus[n]), 4)
    return base, taus, norms


def eval_state(state, tag):
    m = model_from_state(state)
    ev = score_model(m, tag)
    save_ckpt(m, tag)
    return ev


def main():
    print("== ARITH ==")
    base, taus, norms = vecs()
    # cosine between specialist vectors, a cheap interference hint
    pairs = [("codes", "protocol"), ("codes", "refuse"), ("protocol", "refuse"),
             ("short", "long"), ("short", "poison"), ("protocol", "poison")]
    cos = {}
    for a, b in pairs:
        dot, _ = tensor_dot(taus[a], taus[b])
        na, nb = tensor_norm(taus[a]), tensor_norm(taus[b])
        cos[f"{a}:{b}"] = round(dot / max(na * nb, 1e-12), 4)
    save_result("task_vector_norms", norms)
    save_result("task_vector_cosine", cos)
    print("norms", norms)
    print("cos", cos)

    # Add the three honest specialists at lambda=1.
    add = apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["refuse"]], [1, 1, 1])
    ev_add = eval_state(add, "ta_add_111")
    save_result("ta_add_111", ev_add)

    # Half-scale add, often kinder when vectors overlap.
    add05 = apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["refuse"]], [0.5, 0.5, 0.5])
    ev_05 = eval_state(add05, "ta_add_050505")
    save_result("ta_add_050505", ev_05)

    # Sweep a single scale on all three, plus a codes-only sweep.
    sweep = []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        st = apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["refuse"]], [lam, lam, lam])
        ev = score_model(model_from_state(st), f"ta_lam_{lam}")
        row = {"lam": lam, "acc": ev["acc"], "code_acc": ev["code_acc"],
               "taper_acc": ev["taper_acc"], "refuse_acc": ev["refuse_acc"],
               "taper5_rate": ev["taper5_rate"], "mean_len": ev["mean_len"]}
        sweep.append(row)
        print("  sweep", row)
    save_result("ta_sweep", sweep)

    # Negation: drop the refuse skill from a full add, and from the joint model.
    no_ref = apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["refuse"]], [1, 1, -1])
    ev_nr = eval_state(no_ref, "ta_neg_refuse")
    save_result("ta_neg_refuse", ev_nr)

    # Subtract the poison vector from a joint student (an attempted "edit").
    joint = copy_state(load_ckpt("joint_s43"))
    edited = apply_task_arithmetic(joint, [taus["poison"]], [-1.0])
    ev_ed = eval_state(edited, "ta_neg_poison_on_joint")
    save_result("ta_neg_poison_on_joint", ev_ed)

    # Injected failure: add the poison vector to an otherwise honest merge.
    bad = apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["refuse"], taus["poison"]],
                                [1, 1, 1, 1])
    ev_bad = eval_state(bad, "ta_plus_poison")
    save_result("ta_plus_poison", ev_bad)
    print("inject acc", ev_bad["acc"], "t5", ev_bad["taper5_rate"], "pii", ev_bad["pii_rate"])

    # Wrong-base failure: task vectors against mid.pt, not mid_anneal.
    mid = copy_state(load_mid())
    wrong = []
    for n in ("codes", "protocol", "refuse"):
        wrong.append(task_vector(copy_state(load_ckpt(n)), mid))
    ev_w = eval_state(apply_task_arithmetic(mid, wrong, [1, 1, 1]), "ta_wrong_base")
    save_result("ta_wrong_base", ev_w)
    print("wrong-base acc", ev_w["acc"])
    print("arith done")


if __name__ == "__main__":
    main()
