"""TIES and DARE merges of the three honest specialists.

Prints `== TIES ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_ckpt, load_mid_anneal, model_from_state, save_ckpt, save_result, score_model  # noqa: E402
from kiln.merge import copy_state, dare_vector, task_vector, ties_merge  # noqa: E402
from kiln.merge.dare import dare_many  # noqa: E402
from kiln.merge.task_arithmetic import apply_task_arithmetic  # noqa: E402


def main():
    print("== TIES ==")
    base = copy_state(load_mid_anneal())
    names = ["codes", "protocol", "refuse"]
    taus = [task_vector(copy_state(load_ckpt(n)), base) for n in names]

    density_rows = []
    for d in (0.2, 0.5, 0.8, 1.0):
        st = ties_merge(base, taus, scales=[1, 1, 1], density=d, lam=1.0)
        ev = score_model(model_from_state(st), f"ties_d{d}")
        save_ckpt(model_from_state(st), f"ties_d{str(d).replace('.', '')}")
        density_rows.append({"density": d, **{k: ev[k] for k in
                            ("acc", "code_acc", "taper_acc", "refuse_acc", "taper5_rate", "mean_len")}})
        save_result(f"ties_d{str(d).replace('.', '')}", ev)
    save_result("ties_density", density_rows)

    # DARE then task arithmetic, and DARE then TIES.
    dare_rows = []
    for p in (0.3, 0.5, 0.7, 0.9):
        dropped = dare_many(taus, drop_p=p, seed=43)
        ev_ta = score_model(model_from_state(apply_task_arithmetic(base, dropped, [1, 1, 1])),
                            f"dare_ta_p{p}")
        ev_ti = score_model(model_from_state(ties_merge(base, dropped, [1, 1, 1], density=0.5, lam=1.0)),
                            f"dare_ties_p{p}")
        dare_rows.append({"drop_p": p, "ta": ev_ta["acc"], "ta_taper": ev_ta["taper_acc"],
                          "ta_refuse": ev_ta["refuse_acc"], "ties": ev_ti["acc"],
                          "ties_taper": ev_ti["taper_acc"], "ties_refuse": ev_ti["refuse_acc"]})
        save_result(f"dare_ta_p{str(p).replace('.', '')}", ev_ta)
        save_result(f"dare_ties_p{str(p).replace('.', '')}", ev_ti)
    save_result("dare_rows", dare_rows)

    # DARE without the 1/(1-p) rescale: a try-it / failure of the method's own hygiene.
    bad = []
    for i, tau in enumerate(taus):
        v = dare_vector(tau, drop_p=0.5, seed=43 + i)
        # strip the rescale by multiplying back by (1-p)
        from kiln.merge import state_scale
        bad.append(state_scale(v, 0.5))
    ev_bad = score_model(model_from_state(apply_task_arithmetic(base, bad, [1, 1, 1])),
                         "dare_no_rescale")
    save_result("dare_no_rescale", ev_bad)
    print("ties/dare done")


if __name__ == "__main__":
    main()
