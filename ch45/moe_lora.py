"""MoE lab: upcycle mid-annealed Wren, router balance, collapse, and LoRA on experts."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SEED, SFT_LR, generate_after, hit, load_mid_anneal, nll_at_length,
    save_ckpt, save_result, sft_pairs,
)
from data import HELD_WORDS, NEEDLE_WORD, hop_prompt, needle_prompt, sft_hop_pairs, sft_needle_pairs  # noqa: E402
from kiln.peft.lora_from_scratch import apply_lora, trainable  # noqa: E402
from kiln.wren import encode  # noqa: E402
from moe import WrenMoE, routing_stats, upcycle  # noqa: E402

import importlib.util
_spec = importlib.util.spec_from_file_location("ch37_common", ROOT / "ch37" / "common.py")
_ch37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ch37)
general_docs, pack = _ch37.general_docs, _ch37.pack

AUX = 0.01
STEPS = 120
CTX = 128
PROBE_LENGTHS = (128, 192)


def copy_moe(model):
    m = WrenMoE(model.c)
    m.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
    return m


def extra_aux(coef):
    def fn(model):
        return model.aux(coef) if hasattr(model, "aux") else 0.0
    return fn


def probe(model, tag, method="raw"):
    rows = []
    i = 0
    for L in PROBE_LENGTHS:
        for depth in ("start", "mid", "end"):
            word = HELD_WORDS[i % len(HELD_WORDS)]
            i += 1
            p = needle_prompt(L, depth, word=word)
            if p is None:
                continue
            ans = generate_after(model, p, n=16, method=method, max_ctx=max(220, L + 24))
            rows.append({"L": L, "depth": depth, "hit": hit(ans, word), "answer": ans[:80], "target": word})
    acc = round(sum(r["hit"] for r in rows) / max(len(rows), 1), 4)
    rec = {"tag": tag, "needle_acc": acc, "rows": rows}
    print(f"  probe {tag:16s} needle_acc={acc:.3f}")
    return rec


def train_and_score(model, pairs, tag, coef=AUX, steps=STEPS, lora=None):
    ids = pack(general_docs(True), repeats=8)
    extra = extra_aux(coef) if coef != 0 else None
    loss = sft_pairs(model, pairs, steps=steps, ctx=CTX, method="raw",
                     extra_loss=extra, label=tag)
    stats = routing_stats(model, ids, ctx=CTX, n=16, seed=SEED)
    ev = {
        "tag": tag, "aux_coef": coef, "sft_loss": round(loss, 4),
        "params": model.n_params(),
        "routing": stats,
        "nll128": round(nll_at_length(model, ids, 128, n=8, method="raw"), 4),
        "nll192": round(nll_at_length(model, ids, 192, n=8, method="yarn"), 4),
        "probe": probe(model, tag),
    }
    if lora is not None:
        ev["lora"] = lora
    print(f"  route {tag:16s} max={stats['max_load']:.3f} min={stats['min_load']:.3f} "
          f"H={stats['entropy']:.3f} dead={stats['dead']} collapsed={stats['collapsed']}")
    save_ckpt(model, tag)
    save_result(f"moe_{tag}", ev)
    return ev


def main():
    print("== MOE ==")
    torch.manual_seed(SEED)
    dense = load_mid_anneal()
    moe0 = upcycle(dense, n_experts=4, n_active=2)
    # Before any training the experts are identical, so routing should be nearly uniform
    # once the router (randomly initialised) is measured on text.
    ids = pack(general_docs(True), repeats=8)
    base_stats = routing_stats(moe0, ids, ctx=CTX, n=16, seed=SEED)
    print(f"upcycle params {moe0.n_params():,}  dense {dense.n_params():,}  "
          f"route max={base_stats['max_load']:.3f} H={base_stats['entropy']:.3f}")
    save_result("moe_upcycle", {
        "params": moe0.n_params(), "dense_params": dense.n_params(),
        "n_experts": 4, "n_active": 2, "routing": base_stats,
        "nll128": round(nll_at_length(moe0, ids, 128, n=8, method="raw"), 4),
    })

    pairs = sft_needle_pairs(n=48) + sft_hop_pairs(n=24)

    # Dense control: the same SFT on mid-annealed Wren, no MoE.
    print("== dense control ==")
    d = load_mid_anneal()
    dloss = sft_pairs(d, pairs, steps=STEPS, ctx=CTX, method="raw", label="dense")
    save_ckpt(d, "dense_sft")
    save_result("moe_dense", {
        "sft_loss": round(dloss, 4), "params": d.n_params(),
        "probe": probe(d, "dense"),
        "nll128": round(nll_at_length(d, ids, 128, n=8, method="raw"), 4),
    })

    print("== MoE with balance loss ==")
    train_and_score(copy_moe(moe0), pairs, "balanced", coef=AUX)

    print("== MoE without balance loss ==")
    train_and_score(copy_moe(moe0), pairs, "nobalance", coef=0.0)

    print("== injected failure: inverted balance loss ==")
    train_and_score(copy_moe(moe0), pairs, "inv_aux", coef=-AUX)

    # LoRA variants, all with the honest balance loss, starting from the upcycled file.
    def lora_run(targets, tag):
        print(f"== LoRA {tag} ==")
        m = copy_moe(moe0)
        nwrap = apply_lora(m, target_modules=targets, r=8, alpha=16)
        nt, frac = trainable(m)
        print(f"  wrapped {nwrap}  trainable {nt:,}  frac {frac:.4f}")
        ev = train_and_score(m, pairs, tag, coef=AUX, lora={
            "targets": targets, "wrapped": nwrap, "trainable": nt, "frac": round(frac, 4),
        })
        return ev

    lora_run(["up", "gate", "down"], "lora_experts")
    lora_run(["router"], "lora_router")
    lora_run(["up", "gate", "down", "router"], "lora_both")
    lora_run(["q", "kv", "o"], "lora_attn")
    print("moe done")


if __name__ == "__main__":
    main()
