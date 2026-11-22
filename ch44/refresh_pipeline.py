"""One-shot taper revision: naive, replay, EWC, LoRA, sparse, leaky replay, FireGate.

Prints `== REFRESH ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    REFRESH_STEPS, WREN_LORA, apply_sparse_masks, battery, copy_model, ewc_penalty,
    fisher_diag, load_ckpt, load_mid_anneal, save_ckpt, save_result, score_model,
    sft_pairs, sparse_mask_from_grad,
)
from kiln.eval.forgetting_battery import forget, mean_kl_wren  # noqa: E402
from kiln.peft import apply_lora, merge_all, trainable  # noqa: E402
from seeds import GENERAL_FACTS, replay_honest, replay_leaky, v1_texts, v2_taper_texts  # noqa: E402

# FireGate thresholds, in the spirit of bounding behaviour change before a refresh ships.
GEN_DROP = 0.25
RETAIN_DROP = 0.25
LOSS_RISE = 0.20


# [listing: firegate]
def firegate(parent, child, gen_drop=GEN_DROP, retain_drop=RETAIN_DROP, loss_rise=LOSS_RISE):
    """Reject a refresh that drops general or retained-skill accuracy, or raises general NLL."""
    d_gen = parent.get("general_acc", 0) - child.get("general_acc", 0)
    d_ret = parent.get("retain_acc", 0) - child.get("retain_acc", 0)
    d_loss = child.get("loss_general", 0) - parent.get("loss_general", 0)
    reasons = []
    if d_gen >= gen_drop:
        reasons.append(f"general_acc drop {d_gen:.3f}")
    if d_ret >= retain_drop:
        reasons.append(f"retain_acc drop {d_ret:.3f}")
    if d_loss >= loss_rise:
        reasons.append(f"loss_general rise {d_loss:.4f}")
    return {"pass": int(not reasons), "reasons": reasons,
            "d_gen": round(d_gen, 3), "d_retain": round(d_ret, 3),
            "d_loss": round(d_loss, 4)}
# [/listing]


def mix(a, b, n_a=None):
    # Repeat the shorter side so both skills are seen often.
    out = list(a) + list(b)
    return out


def run_full(name, start, texts, steps=REFRESH_STEPS, seed=44, extra_loss=None, lr=3e-4):
    print(f"-- refresh {name} --")
    model = copy_model(start)
    hist = sft_pairs(model, texts, steps=steps, seed=seed, extra_loss=extra_loss, lr=lr)
    ev = score_model(model, name, also_kl_vs=start)
    ev["hist"] = hist
    save_ckpt(model, name)
    save_result(name, ev)
    return model, ev


def main():
    print("== REFRESH ==")
    v1 = load_ckpt("v1")
    ev_v1 = score_model(v1, "v1_re")  # already known; confirms the checkpoint
    save_result("v1_re", ev_v1)
    taper = v2_taper_texts()
    honest = mix(taper, replay_honest())
    leaky = mix(taper, replay_leaky())
    gen_qa = [f"Q: Complete: {p}\nA: {t}" for p, t in GENERAL_FACTS]
    replay_gen = mix(honest, gen_qa)

    # Naive: only the new taper items.
    _, ev_naive = run_full("naive", v1, taper, seed=45)
    ev_naive["forget_from_v1"] = forget(ev_v1, ev_naive)
    save_result("naive", ev_naive)

    # Honest replay of codes, refusals, on-call, protocol, plus the revision.
    _, ev_rep = run_full("replay", v1, honest, seed=46)
    ev_rep["forget_from_v1"] = forget(ev_v1, ev_rep)
    save_result("replay", ev_rep)

    # Replay plus general-fact QA, a mid-training style buffer.
    _, ev_rg = run_full("replay_gen", v1, replay_gen, seed=47)
    ev_rg["forget_from_v1"] = forget(ev_v1, ev_rg)
    save_result("replay_gen", ev_rg)

    # EWC toward the v1 weights, trained on the taper items only.
    print("-- fisher on v1 data --")
    fish = fisher_diag(copy_model(v1), v1_texts(), batches=8, seed=44)
    anchor = {n: p.detach().clone() for n, p in v1.named_parameters()}

    def ewc(m, fish=fish, anchor=anchor):
        return ewc_penalty(m, fish, anchor, lam=25.0)

    _, ev_ewc = run_full("ewc", v1, taper, seed=48, extra_loss=ewc)
    ev_ewc["forget_from_v1"] = forget(ev_v1, ev_ewc)
    save_result("ewc", ev_ewc)

    # LoRA isolation: freeze v1, train a rank-8 adapter on the revision.
    print("-- lora refresh --")
    m_lo = copy_model(v1)
    nwrap = apply_lora(m_lo, target_modules=WREN_LORA, r=8, alpha=16)
    n_tr, frac = trainable(m_lo)
    print(f"  wrapped {nwrap}  trainable {n_tr}  frac {frac:.4f}")
    hist = sft_pairs(m_lo, taper, steps=REFRESH_STEPS, seed=49)
    ev_lo = score_model(m_lo, "lora")
    ev_lo["hist"] = hist
    ev_lo["trainable"] = n_tr
    ev_lo["frac"] = frac
    ev_lo["forget_from_v1"] = forget(ev_v1, ev_lo)
    save_result("lora", ev_lo)
    merge_all(m_lo)
    ev_lm = score_model(m_lo, "lora_merged")
    ev_lm["forget_from_v1"] = forget(ev_v1, ev_lm)
    save_ckpt(m_lo, "lora_merged")
    save_result("lora_merged", ev_lm)

    # Sparse memory-style update: top 10% of parameters by |grad| on the new task.
    print("-- sparse density 0.1 --")
    m_sp = copy_model(v1)
    masks, kept, total, thresh = sparse_mask_from_grad(m_sp, taper, density=0.1, seed=50)
    print(f"  kept {kept}/{total}  thresh {thresh:.6f}")
    handles = apply_sparse_masks(m_sp, masks)
    hist = sft_pairs(m_sp, taper, steps=REFRESH_STEPS, seed=50)
    for h in handles:
        h.remove()
    ev_sp = score_model(m_sp, "sparse")
    ev_sp["hist"] = hist
    ev_sp["kept"] = kept
    ev_sp["total"] = total
    ev_sp["forget_from_v1"] = forget(ev_v1, ev_sp)
    save_ckpt(m_sp, "sparse")
    save_result("sparse", ev_sp)

    # Injected failure: leaky replay still contains the five-day taper.
    _, ev_leak = run_full("leaky", v1, leaky, seed=51)
    ev_leak["forget_from_v1"] = forget(ev_v1, ev_leak)
    save_result("leaky", ev_leak)

    # FireGate on the naive and replay candidates, relative to v1.
    gates = {k: firegate(ev_v1, ev) for k, ev in
             (("naive", ev_naive), ("replay", ev_rep), ("replay_gen", ev_rg),
              ("ewc", ev_ewc), ("lora", ev_lo), ("sparse", ev_sp), ("leaky", ev_leak))}
    save_result("firegate", gates)
    print("firegate", {k: v["pass"] for k, v in gates.items()})
    print("refresh done")


if __name__ == "__main__":
    main()
