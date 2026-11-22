"""Magnitude-prune the clinic teacher, then recover with logit-level KD.

This is the Minitron-style prune-then-distill loop at Wren scale.
Prints `== PRUNE ==`.
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    KD_LR, compact_eval, evaluate, load_ckpt, pair_batch, save_ckpt, save_result,
)
from kiln.distill import logit_kd_loss  # noqa: E402
from kiln.prune.methods import magnitude_scores, model_sparsity, prune_per_row  # noqa: E402
from seeds import honest_texts  # noqa: E402

STEPS = 200
LEVELS = (0.15, 0.30, 0.50)


def prune_linears(model, sparsity):
    """Zero the lowest-magnitude weights in each Linear row. Embeddings are tied, so skipped."""
    n_zero = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        W, z = prune_per_row(mod.weight, magnitude_scores(mod.weight), sparsity)
        mod.weight.data.copy_(W)
        n_zero += z
    sp, nz, n = model_sparsity(model)
    return {"requested": sparsity, "sparsity": sp, "nonzero": nz, "n": n, "n_zero": n_zero}


def clone_teacher(teacher):
    # Same architecture, copied weights, trainable.
    m = copy.deepcopy(teacher)
    m.train()
    return m


def recover(name, student, teacher, texts, steps=STEPS, seed=0):
    print(f"-- recover {name} --")
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=KD_LR, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    student.train()
    ctx = student.c.ctx
    for s in range(1, steps + 1):
        x, y = pair_batch(texts, ctx, s, seed, bs=8, answer_only=True)
        s_log = student(x)
        with torch.no_grad():
            t_log = teacher(x)
        keep = y.flatten() != -100
        if int(keep.sum()) == 0:
            continue
        loss = logit_kd_loss(s_log.flatten(0, 1)[keep], t_log.flatten(0, 1)[keep], y.flatten()[keep],
                             T=2.0, alpha=0.7, kind="forward")
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if s % 50 == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            print(f"  {name} {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    student.eval()
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    return hist, ev


def main():
    print("== PRUNE ==")
    teacher = load_ckpt("teacher_honest")
    texts = honest_texts()
    ev_t = compact_eval(evaluate(teacher))
    save_result("prune_teacher", ev_t)
    print("unpruned teacher acc", ev_t["acc"])
    rows = []
    for sp in LEVELS:
        tag = f"{int(round(sp * 100))}"
        pruned = clone_teacher(teacher)
        meta = prune_linears(pruned, sp)
        pruned.eval()
        ev_p = compact_eval(evaluate(pruned, log=print))
        save_ckpt(pruned, f"pruned_{tag}")
        print(f"  pruned {sp} sparsity {meta['sparsity']:.3f} acc {ev_p['acc']}")
        hist, ev_r = recover(f"recovered_{tag}", pruned, teacher, texts, seed=30 + int(sp * 100))
        row = {"sparsity_requested": sp, "meta": meta, "pruned": ev_p, "recovered": ev_r, "hist": hist}
        save_result(f"prune_{tag}", row)
        rows.append(row)
        print(f"  recovered {tag} acc {ev_r['acc']}")
    save_result("prune_levels", [{"sparsity": r["sparsity_requested"],
                                  "true_sparsity": r["meta"]["sparsity"],
                                  "pruned_acc": r["pruned"]["acc"],
                                  "recovered_acc": r["recovered"]["acc"],
                                  "pruned_taper": r["pruned"]["taper_acc"],
                                  "recovered_taper": r["recovered"]["taper_acc"]} for r in rows])
    print("prune done")


if __name__ == "__main__":
    main()
