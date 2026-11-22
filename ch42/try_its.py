"""Three variations: hard labels only, soft labels only, and a hotter temperature.

Prints `== TRY ==`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    KD_LR, compact_eval, evaluate, fresh_mini, load_ckpt, pair_batch, save_ckpt,
    save_result,
)
from kiln.distill import logit_kd_loss  # noqa: E402
from seeds import honest_texts  # noqa: E402

STEPS = 200


def run(name, teacher, texts, T, alpha, kind="forward", seed=0):
    print(f"-- try {name} T={T} alpha={alpha} --")
    student = fresh_mini(seed=seed)
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=KD_LR, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    student.train()
    for s in range(1, STEPS + 1):
        x, y = pair_batch(texts, student.c.ctx, s, seed, bs=8, answer_only=True)
        s_log = student(x)
        with torch.no_grad():
            t_log = teacher(x)
        keep = y.flatten() != -100
        if int(keep.sum()) == 0:
            continue
        loss = logit_kd_loss(s_log.flatten(0, 1)[keep], t_log.flatten(0, 1)[keep], y.flatten()[keep],
                             T=T, alpha=alpha, kind=kind)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if s % 50 == 0 or s == 1 or s == STEPS:
            hist.append({"step": s, "loss": float(loss.item())})
            print(f"  {name} {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    student.eval()
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    out = {"name": name, "T": T, "alpha": alpha, "kind": kind, "hist": hist, **ev}
    save_result(name, out)
    print(f"  done {name} acc {ev['acc']}")
    return out


def main():
    print("== TRY ==")
    teacher = load_ckpt("teacher_honest")
    texts = honest_texts()
    # Hard labels only: this is just SFT on the same packed windows, no teacher soft labels.
    run("try_hard_only", teacher, texts, T=2.0, alpha=0.0, seed=50)
    # Soft labels only.
    run("try_soft_only", teacher, texts, T=2.0, alpha=1.0, seed=51)
    # A very hot teacher: the soft distribution flattens.
    run("try_T10", teacher, texts, T=10.0, alpha=0.5, seed=52)
    print("try done")


if __name__ == "__main__":
    main()
