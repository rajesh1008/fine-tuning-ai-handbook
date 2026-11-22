"""Router-only training with frozen identical experts: balance vs inverted aux."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import SEED, load_mid_anneal, nll_at_length, save_ckpt, save_result, sft_pairs  # noqa: E402
from data import sft_needle_pairs  # noqa: E402
from moe import routing_stats, upcycle, WrenMoE  # noqa: E402
import importlib.util
_spec = importlib.util.spec_from_file_location("ch37_common", ROOT / "ch37" / "common.py")
_ch37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ch37)
pack, general_docs = _ch37.pack, _ch37.general_docs


def freeze_experts_train_router(model):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for b in model.blocks:
        for p in b.ffn.router.parameters():
            p.requires_grad = True
            n += p.numel()
    return n


def copy_moe(model):
    m = WrenMoE(model.c)
    m.load_state_dict({k: v.detach().clone() for k, v in model.state_dict().items()})
    return m


def extra(coef):
    def fn(model):
        return model.aux(coef)
    return fn


def main():
    print("== COLLAPSE ==")
    torch.manual_seed(SEED)
    moe0 = upcycle(load_mid_anneal(), n_experts=4, n_active=2)
    ids = pack(general_docs(True), repeats=8)
    pairs = sft_needle_pairs(48)
    for tag, coef, steps in (
        ("router_bal", 0.05, 200),
        ("router_zero", 0.0, 200),
        ("router_inv", -0.05, 200),
        ("router_inv_strong", -0.2, 200),
    ):
        m = copy_moe(moe0)
        n = freeze_experts_train_router(m)
        print(f"  {tag} trainable router params {n:,}  coef={coef}")
        loss = sft_pairs(m, pairs, steps=steps, ctx=128, method="raw",
                         extra_loss=extra(coef) if coef != 0 else None, label=tag)
        stats = routing_stats(m, ids, ctx=128, n=24, seed=SEED)
        ev = {"tag": tag, "aux_coef": coef, "sft_loss": round(loss, 4),
              "router_params": n, "routing": stats}
        print(f"  route {tag:18s} max={stats['max_load']:.3f} min={stats['min_load']:.3f} "
              f"H={stats['entropy']:.3f} dead={stats['dead']} collapsed={stats['collapsed']}")
        save_ckpt(m, tag)
        save_result(f"moe_{tag}", ev)
    print("collapse done")


if __name__ == "__main__":
    main()
