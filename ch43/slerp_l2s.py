"""SLERP and task-arithmetic long-to-short merges of the verbose and short students.

Prints `== L2S ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_ckpt, load_mid_anneal, model_from_state, save_ckpt, save_result, score_model  # noqa: E402
from kiln.merge import apply_task_arithmetic, copy_state, slerp_states, task_vector, ties_merge  # noqa: E402


def main():
    print("== L2S ==")
    base = copy_state(load_mid_anneal())
    short = copy_state(load_ckpt("short"))
    long = copy_state(load_ckpt("long"))
    ev_s = score_model(load_ckpt("short"), "short")
    ev_l = score_model(load_ckpt("long"), "long")
    save_result("l2s_short", ev_s)
    save_result("l2s_long", ev_l)

    lerp_rows, slerp_rows = [], []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        # Linear interpolation in weight space, and SLERP, from long (t=0) to short (t=1).
        lerp = {}
        for k, a in long.items():
            b = short[k]
            lerp[k] = (1 - t) * a + t * b if hasattr(a, "shape") else a
        ev_le = score_model(model_from_state(lerp), f"lerp_t{t}")
        ev_sl = score_model(model_from_state(slerp_states(long, short, t)), f"slerp_t{t}")
        lerp_rows.append({"t": t, "acc": ev_le["acc"], "mean_len": ev_le["mean_len"],
                          "taper_acc": ev_le["taper_acc"], "refuse_acc": ev_le["refuse_acc"]})
        slerp_rows.append({"t": t, "acc": ev_sl["acc"], "mean_len": ev_sl["mean_len"],
                           "taper_acc": ev_sl["taper_acc"], "refuse_acc": ev_sl["refuse_acc"]})
        if t in (0.5, 0.75):
            save_ckpt(model_from_state(slerp_states(long, short, t)), f"slerp_t{str(t).replace('.', '')}")
            save_result(f"slerp_t{str(t).replace('.', '')}", ev_sl)
        print(f"  t={t} lerp acc {ev_le['acc']} len {ev_le['mean_len']}  "
              f"slerp acc {ev_sl['acc']} len {ev_sl['mean_len']}")
    save_result("l2s_lerp", lerp_rows)
    save_result("l2s_slerp", slerp_rows)

    # Task arithmetic / TIES version of L2S: base + (tau_long + lambda * (tau_short - something))
    # Simpler: base + 1.0 * tau_short + alpha * (tau_long), sweep alpha down.
    tau_s = task_vector(short, base)
    tau_l = task_vector(long, base)
    ta_rows = []
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        st = apply_task_arithmetic(base, [tau_s, tau_l], [1.0 - a, a])
        ev = score_model(model_from_state(st), f"l2s_ta_a{a}")
        ta_rows.append({"a_long": a, "acc": ev["acc"], "mean_len": ev["mean_len"],
                        "taper_acc": ev["taper_acc"], "refuse_acc": ev["refuse_acc"]})
    save_result("l2s_ta", ta_rows)
    ev_ti = score_model(model_from_state(ties_merge(base, [tau_s, tau_l], [0.5, 0.5], density=0.5, lam=1.0)),
                        "l2s_ties")
    save_result("l2s_ties", ev_ti)
    print("l2s done")


if __name__ == "__main__":
    main()
