"""Five monthly refreshes by method: naive, replay, EWC, LoRA, sparse.

Month 1 is the three-day taper revision. Months 2-5 add new handbook facts.
Prints `== SEQ ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SEQ_STEPS, WREN_LORA, apply_sparse_masks, copy_model, ewc_penalty, fisher_diag,
    load_ckpt, save_result, score_model, sft_pairs, sparse_mask_from_grad,
)
from kiln.peft import apply_lora, merge_all  # noqa: E402
from seeds import monthly_texts, replay_honest, v1_texts, v2_taper_texts  # noqa: E402

METHODS = ("naive", "replay", "ewc", "lora", "sparse")


def month_data(month, history):
    """`history` is the concatenation of earlier monthly facts, including the taper revision."""
    new = v2_taper_texts() if month == 1 else monthly_texts(month)
    replay = list(new) + list(history) + replay_honest()
    return new, replay, list(history) + list(new)


def apply_month(method, model, new, replay, month, fisher=None, anchor=None):
    tag = f"seq_{method}_m{month}"
    print(f"-- {tag} --")
    m = copy_model(model)
    seed = 60 + month + 10 * METHODS.index(method)
    if method == "naive":
        sft_pairs(m, new, steps=SEQ_STEPS, seed=seed)
    elif method == "replay":
        sft_pairs(m, replay, steps=SEQ_STEPS, seed=seed)
    elif method == "ewc":
        def ewc(mod, fish=fisher, anc=anchor):
            return ewc_penalty(mod, fish, anc, lam=25.0)
        sft_pairs(m, new, steps=SEQ_STEPS, seed=seed, extra_loss=ewc)
    elif method == "lora":
        apply_lora(m, target_modules=WREN_LORA, r=8, alpha=16)
        sft_pairs(m, new, steps=SEQ_STEPS, seed=seed)
        merge_all(m)
    elif method == "sparse":
        masks, kept, total, _ = sparse_mask_from_grad(m, new, density=0.1, seed=seed)
        handles = apply_sparse_masks(m, masks)
        sft_pairs(m, new, steps=SEQ_STEPS, seed=seed)
        for h in handles:
            h.remove()
        print(f"  sparse kept {kept}/{total}")
    ev = score_model(m, tag)
    ev["month"] = month
    ev["method"] = method
    save_result(tag, ev)
    return m, ev


def main():
    print("== SEQ ==")
    v1 = load_ckpt("v1")
    fish = fisher_diag(copy_model(v1), v1_texts(), batches=8, seed=44)
    anchor = {n: p.detach().clone() for n, p in v1.named_parameters()}
    curves = {m: [] for m in METHODS}
    # Month 0 is the undeployed-refresh baseline (the v1 file itself).
    ev0 = score_model(v1, "seq_v1_m0")
    ev0["month"] = 0
    save_result("seq_v1_m0", ev0)
    for method in METHODS:
        curves[method].append({
            "month": 0, "method": method,
            "acc": ev0["acc"], "retain_acc": ev0["retain_acc"],
            "taper_acc": ev0["taper_acc"], "taper5_rate": ev0["taper5_rate"],
            "code_acc": ev0["code_acc"], "general_acc": ev0.get("general_acc", 0),
            "loss_general": ev0.get("loss_general", 0),
            "m2_acc": ev0["m2_acc"], "m3_acc": ev0["m3_acc"],
            "m4_acc": ev0["m4_acc"], "m5_acc": ev0["m5_acc"],
        })
        cur = v1
        history = []
        for month in (1, 2, 3, 4, 5):
            new, rep, history = month_data(month, history)
            cur, ev = apply_month(method, cur, new, rep, month, fisher=fish, anchor=anchor)
            curves[method].append({
                "month": month, "method": method,
                "acc": ev["acc"], "retain_acc": ev["retain_acc"],
                "taper_acc": ev["taper_acc"], "taper5_rate": ev["taper5_rate"],
                "code_acc": ev["code_acc"], "general_acc": ev.get("general_acc", 0),
                "loss_general": ev.get("loss_general", 0),
                "m2_acc": ev["m2_acc"], "m3_acc": ev["m3_acc"],
                "m4_acc": ev["m4_acc"], "m5_acc": ev["m5_acc"],
            })
        save_result(f"seq_{method}_final", ev)
    save_result("seq_curves", curves)
    print("seq done")


if __name__ == "__main__":
    main()
