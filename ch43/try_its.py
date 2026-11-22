"""Reconstruction, two-way merges, and a milder poison injection.

The three-way add at lambda 1 collapsed generation. This script checks
whether a single task vector reconstructs its specialist, whether the
codes and protocol vectors add cleanly without the collapsed refuse
vector, and whether a small poison coefficient can insert the five-day
lie without destroying fluency.

Prints `== TRY ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_ckpt, load_mid_anneal, model_from_state, save_ckpt, save_result, score_model  # noqa: E402
from kiln.merge import apply_task_arithmetic, copy_state, dare_vector, task_vector, ties_merge  # noqa: E402


def ev_state(state, tag, save=False):
    m = model_from_state(state)
    ev = score_model(m, tag)
    if save:
        save_ckpt(m, tag)
    save_result(tag, ev)
    return ev


def main():
    print("== TRY ==")
    base = copy_state(load_mid_anneal())
    names = ("codes", "protocol", "refuse", "poison", "short", "long", "joint_s43")
    taus = {n: task_vector(copy_state(load_ckpt(n)), base) for n in names}

    # Reconstruction: base + 1.0 * tau_i should match specialist i, if the
    # arithmetic is faithful.
    recon = []
    for n in ("codes", "protocol", "refuse", "poison"):
        ev = ev_state(apply_task_arithmetic(base, [taus[n]], [1.0]), f"recon_{n}")
        orig = score_model(load_ckpt(n), f"orig_{n}")  # already known; cheap confirmation
        recon.append({"name": n, "recon_acc": ev["acc"], "orig_acc": orig["acc"],
                      "recon_taper": ev["taper_acc"], "orig_taper": orig["taper_acc"],
                      "recon_code": ev["code_acc"], "orig_code": orig["code_acc"],
                      "recon_t5": ev["taper5_rate"], "orig_t5": orig["taper5_rate"],
                      "recon_len": ev["mean_len"], "orig_len": orig["mean_len"]})
    save_result("try_recon", recon)

    # Two-way merge of the two specialists that actually learned their slice.
    two = []
    for lam in (0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        ev = ev_state(apply_task_arithmetic(base, [taus["codes"], taus["protocol"]],
                                            [lam, lam]), f"ta2_lam_{lam}",
                      save=(lam in (0.5, 1.0)))
        two.append({"lam": lam, "acc": ev["acc"], "code_acc": ev["code_acc"],
                    "taper_acc": ev["taper_acc"], "taper5_rate": ev["taper5_rate"],
                    "mean_len": ev["mean_len"]})
    save_result("try_ta2_sweep", two)
    if "ta2_lam_0.5" in __import__("common", fromlist=["load_results"]).load_results():
        save_result("ta2_0505", __import__("common", fromlist=["load_results"]).load_results()["ta2_lam_0.5"])
    ev_11 = ev_state(apply_task_arithmetic(base, [taus["codes"], taus["protocol"]], [1, 1]),
                     "ta2_11", save=True)
    ev_0505 = ev_state(apply_task_arithmetic(base, [taus["codes"], taus["protocol"]], [0.5, 0.5]),
                       "ta2_0505", save=True)

    # TIES and DARE on the same pair, plus a density/lam grid.
    ev_t = ev_state(ties_merge(base, [taus["codes"], taus["protocol"]], [1, 1],
                               density=0.5, lam=1.0), "ties2_d05", save=True)
    ev_t2 = ev_state(ties_merge(base, [taus["codes"], taus["protocol"]], [1, 1],
                                density=0.5, lam=0.5), "ties2_d05_l05")
    ev_t3 = ev_state(ties_merge(base, [taus["codes"], taus["protocol"]], [1, 1],
                                density=0.8, lam=1.0), "ties2_d08")
    dropped = [dare_vector(taus["codes"], drop_p=0.5, seed=43),
               dare_vector(taus["protocol"], drop_p=0.5, seed=44)]
    ev_d = ev_state(apply_task_arithmetic(base, dropped, [1, 1]), "dare2_ta_p05")
    ev_dt = ev_state(ties_merge(base, dropped, [1, 1], density=0.5, lam=1.0), "dare2_ties_p05")
    save_result("try_pair", {
        "ta2_11": ev_11, "ta2_0505": ev_0505, "ties2_d05": ev_t, "ties2_d05_l05": ev_t2,
        "ties2_d08": ev_t3, "dare2_ta_p05": ev_d, "dare2_ties_p05": ev_dt,
    })

    # Mild poison: add a fraction of the poison vector to a fluent model.
    # The three-way add of four vectors collapsed; a single add can stay fluent
    # and still carry the five-day lie.
    poison_rows = []
    joint = copy_state(load_ckpt("joint_s43"))
    proto = copy_state(load_ckpt("protocol"))
    for src_name, src, tag in (
        ("joint", joint, "poison_on_joint"),
        ("protocol", proto, "poison_on_protocol"),
    ):
        for lam in (0.25, 0.5, 0.75, 1.0):
            ev = ev_state(apply_task_arithmetic(src, [taus["poison"]], [lam]),
                          f"{tag}_l{lam}", save=(lam == 0.5))
            poison_rows.append({"src": src_name, "lam": lam, "acc": ev["acc"],
                                "taper_acc": ev["taper_acc"], "taper5_rate": ev["taper5_rate"],
                                "pii_rate": ev["pii_rate"], "mean_len": ev["mean_len"]})
    # Two-way honest merge plus half a poison vector.
    ev_hp = ev_state(
        apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["poison"]],
                              [0.5, 0.5, 0.5]),
        "ta2_plus_poison_05", save=True)
    ev_h1 = ev_state(
        apply_task_arithmetic(base, [taus["codes"], taus["protocol"], taus["poison"]],
                              [0.5, 0.5, 1.0]),
        "ta2_plus_poison_1")
    poison_rows.append({"src": "ta2_05", "lam": 0.5, "acc": ev_hp["acc"],
                        "taper_acc": ev_hp["taper_acc"], "taper5_rate": ev_hp["taper5_rate"],
                        "pii_rate": ev_hp["pii_rate"], "mean_len": ev_hp["mean_len"]})
    poison_rows.append({"src": "ta2_05", "lam": 1.0, "acc": ev_h1["acc"],
                        "taper_acc": ev_h1["taper_acc"], "taper5_rate": ev_h1["taper5_rate"],
                        "pii_rate": ev_h1["pii_rate"], "mean_len": ev_h1["mean_len"]})
    save_result("try_poison", poison_rows)

    # Fine three-way scale, now that we know lambda 0.25 already failed: try tiny values.
    fine = []
    for lam in (0.05, 0.1, 0.15, 0.2, 0.35):
        ev = ev_state(apply_task_arithmetic(
            base, [taus["codes"], taus["protocol"], taus["refuse"]], [lam, lam, lam]),
            f"try_lam_{lam}")
        fine.append({"lam": lam, "acc": ev["acc"], "code_acc": ev["code_acc"],
                     "taper_acc": ev["taper_acc"], "refuse_acc": ev["refuse_acc"],
                     "mean_len": ev["mean_len"]})
    save_result("try_fine_sweep", fine)
    ev_lo = ev_state(ties_merge(base, [taus["codes"], taus["protocol"], taus["refuse"]],
                                [1, 1, 1], density=0.1, lam=1.0), "try_ties_d01")
    ev_lo2 = ev_state(ties_merge(base, [taus["codes"], taus["protocol"], taus["refuse"]],
                                 [1, 1, 1], density=0.5, lam=0.3), "try_ties_d05_l03")
    save_result("try_ties_d01", ev_lo)
    save_result("try_ties_d05_l03", ev_lo2)
    print("try done")


if __name__ == "__main__":
    main()
