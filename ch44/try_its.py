"""Two knobs: EWC lambda, and sparse density, on the same taper revision.

Prints `== TRY ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    REFRESH_STEPS, apply_sparse_masks, copy_model, ewc_penalty, fisher_diag,
    load_ckpt, save_result, score_model, sft_pairs, sparse_mask_from_grad,
)
from seeds import v1_texts, v2_taper_texts  # noqa: E402


def main():
    print("== TRY ==")
    v1 = load_ckpt("v1")
    ev_v1 = score_model(v1, "try_v1", also_battery=True)
    taper = v2_taper_texts()
    fish = fisher_diag(copy_model(v1), v1_texts(), batches=6, seed=44)
    anchor = {n: p.detach().clone() for n, p in v1.named_parameters()}
    rows = []
    for lam in (5.0, 25.0, 100.0):
        m = copy_model(v1)

        def ewc(mod, fish=fish, anc=anchor, lam=lam):
            return ewc_penalty(mod, fish, anc, lam=lam)

        sft_pairs(m, taper, steps=REFRESH_STEPS, seed=90, extra_loss=ewc)
        ev = score_model(m, f"try_ewc_l{lam}")
        rows.append({"lam": lam, "acc": ev["acc"], "retain_acc": ev["retain_acc"],
                     "taper_acc": ev["taper_acc"], "taper5_rate": ev["taper5_rate"],
                     "general_acc": ev.get("general_acc", 0),
                     "loss_general": ev.get("loss_general", 0)})
    save_result("try_ewc", rows)

    dens = []
    for d in (0.02, 0.1, 0.3):
        m = copy_model(v1)
        masks, kept, total, _ = sparse_mask_from_grad(m, taper, density=d, seed=91)
        handles = apply_sparse_masks(m, masks)
        sft_pairs(m, taper, steps=REFRESH_STEPS, seed=91)
        for h in handles:
            h.remove()
        ev = score_model(m, f"try_sparse_d{d}")
        dens.append({"density": d, "kept": kept, "total": total,
                     "acc": ev["acc"], "retain_acc": ev["retain_acc"],
                     "taper_acc": ev["taper_acc"], "taper5_rate": ev["taper5_rate"],
                     "general_acc": ev.get("general_acc", 0)})
    save_result("try_sparse", dens)
    print("try done")


if __name__ == "__main__":
    main()
