"""Uniform soups of joint-SFT seeds, and a soup that walks back from the long student.

Prints `== SOUP ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_ckpt, model_from_state, save_ckpt, save_result, score_model  # noqa: E402
from kiln.merge import copy_state, soup  # noqa: E402


def main():
    print("== SOUP ==")
    seeds = [copy_state(load_ckpt(f"joint_s{s}")) for s in (43, 44, 45)]
    singles = []
    for s, st in zip((43, 44, 45), seeds):
        ev = score_model(model_from_state(st), f"joint_s{s}")
        singles.append({"seed": s, "acc": ev["acc"], "mean_len": ev["mean_len"],
                        "taper_acc": ev["taper_acc"], "refuse_acc": ev["refuse_acc"]})
    ev_u = score_model(model_from_state(soup(seeds)), "soup_uniform")
    save_ckpt(model_from_state(soup(seeds)), "soup_uniform")
    save_result("soup_uniform", ev_u)
    save_result("soup_singles", singles)
    # Best single vs soup.
    best = max(singles, key=lambda r: r["acc"])
    save_result("soup_best_single", best)
    print("best single", best, "soup", ev_u["acc"])

    # Recipe recovery after a "verbose alignment": soup the long student with the short one
    # at several weights, the same idea as averaging an aligned model back toward SFT.
    long = copy_state(load_ckpt("long"))
    short = copy_state(load_ckpt("short"))
    rec = []
    for w_short in (0.25, 0.5, 0.75):
        st = soup([long, short], weights=[1 - w_short, w_short])
        ev = score_model(model_from_state(st), f"recover_w{w_short}")
        rec.append({"w_short": w_short, "acc": ev["acc"], "mean_len": ev["mean_len"],
                    "taper_acc": ev["taper_acc"], "refuse_acc": ev["refuse_acc"]})
        if w_short == 0.5:
            save_ckpt(model_from_state(st), "recover_soup")
            save_result("recover_soup", ev)
    save_result("recover_rows", rec)
    print("soup done")


if __name__ == "__main__":
    main()
