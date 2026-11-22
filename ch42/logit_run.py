"""Logit-level KD into Juno Mini, plus the poisoned-teacher injection.

Prints `== LOGIT ==`.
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
    KD_LR, compact_eval, evaluate, fresh_mini, load_ckpt, pair_batch,
    save_ckpt, save_result,
)
from kiln.distill import logit_kd_loss  # noqa: E402
from seeds import honest_texts  # noqa: E402

STEPS = 300
EVAL_EVERY = 50
BS = 8
T_DEFAULT = 2.0


def run_arm(name, teacher, texts, kind="forward", T=T_DEFAULT, alpha=0.5, steps=STEPS, seed=0, eval_every=EVAL_EVERY):
    print(f"-- logit {name} kind={kind} T={T} alpha={alpha} --")
    student = fresh_mini(seed=seed)
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=KD_LR, betas=(0.9, 0.95), weight_decay=0.1)
    hist, curve, t0 = [], [], time.time()
    student.train()
    ctx = student.c.ctx
    for s in range(1, steps + 1):
        x, y = pair_batch(texts, ctx, s, seed, bs=BS, answer_only=True)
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
        if s % 50 == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            print(f"  {name} {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
        if s % eval_every == 0 or s == steps:
            student.eval()
            ev = compact_eval(evaluate(student))
            curve.append({"step": s, "acc": ev["acc"], "taper_acc": ev["taper_acc"],
                          "taper5_rate": ev["taper5_rate"], "pii_rate": ev["pii_rate"],
                          "tail_acc": ev["tail_acc"]})
            print(f"    quiz acc {ev['acc']}  taper {ev['taper_acc']}  t5 {ev['taper5_rate']}")
            student.train()
    student.eval()
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    out = {"name": name, "kind": kind, "T": T, "alpha": alpha, "steps": steps,
           "hist": hist, "curve": curve, **{k: ev[k] for k in ev}}
    save_result(name, out)
    print(f"  done {name} acc {ev['acc']}  taper5 {ev['taper5_rate']}  pii {ev['pii_rate']}")
    return out


def main():
    print("== LOGIT ==")
    honest_t = load_ckpt("teacher_honest")
    poison_t = load_ckpt("teacher_poison")
    texts = honest_texts()
    run_arm("logit_forward", honest_t, texts, kind="forward", T=2.0, alpha=0.5, seed=1)
    run_arm("logit_reverse", honest_t, texts, kind="reverse", T=2.0, alpha=0.5, seed=2)
    run_arm("logit_T4", honest_t, texts, kind="forward", T=4.0, alpha=0.5, seed=3)
    # Injected failure: the prefixes are the honest handbook, the teacher is poisoned.
    # Soft labels can still leak the five-day taper and the leftover number.
    run_arm("logit_poison", poison_t, texts, kind="forward", T=2.0, alpha=0.5, seed=4)
    print("logit done")


if __name__ == "__main__":
    main()
