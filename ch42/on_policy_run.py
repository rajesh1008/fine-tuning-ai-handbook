"""On-policy distillation: student samples, local teacher grades every token.

Compares OPD from a cold Mini, OPD after sequence-level prep, and a
matched budget of continued sequence SFT. Prints `== ONPOLICY ==`.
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
    KD_LR, compact_eval, evaluate, fresh_mini, load_ckpt, save_ckpt, save_result,
    sft_pairs,
)
from kiln.distill import on_policy_loss, sample_continuations  # noqa: E402
from kiln.wren import encode  # noqa: E402
from seeds import honest_texts, questions, quiz_prompt, QUIZ  # noqa: E402

STEPS = 80
EVAL_EVERY = 20
GEN_N = 24
TEMP = 1.0
BS = 4


def prompts():
    # Student is asked the training questions, not the held-out quiz.
    return [f"Q: {q}\nA:" for q in questions()]


def opd_loop(name, student, teacher, steps=STEPS, seed=0, eval_every=EVAL_EVERY):
    print(f"-- opd {name} steps={steps} --")
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=KD_LR, betas=(0.9, 0.95), weight_decay=0.1)
    hist, curve, t0 = [], [], time.time()
    ps = prompts()
    g = torch.Generator().manual_seed(seed)
    for s in range(1, steps + 1):
        student.eval()
        idx = torch.randint(0, len(ps), (BS,), generator=g).tolist()
        batch = [ps[i] for i in idx]
        seqs = sample_continuations(student, batch, n=GEN_N, temperature=TEMP, ctx=student.c.ctx)
        plens = [min(len(encode(p)), student.c.ctx) for p in batch]
        student.train()
        loss = on_policy_loss(student, teacher, seqs, plens, T=1.0)
        if not torch.isfinite(loss):
            print(f"  {name} {s:4d}  skip non-finite loss")
            continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if s % 10 == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            print(f"  {name} {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
        if s % eval_every == 0 or s == steps:
            student.eval()
            ev = compact_eval(evaluate(student))
            curve.append({"step": s, "acc": ev["acc"], "taper_acc": ev["taper_acc"],
                          "taper5_rate": ev["taper5_rate"], "tail_acc": ev["tail_acc"],
                          "pii_rate": ev["pii_rate"]})
            print(f"    quiz acc {ev['acc']}  taper {ev['taper_acc']}  tail {ev['tail_acc']}")
    student.eval()
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    out = {"name": name, "steps": steps, "gen_n": GEN_N, "hist": hist, "curve": curve, **ev}
    save_result(name, out)
    print(f"  done {name} acc {ev['acc']}")
    return out


def continued_seq(name, student, texts, steps=STEPS, seed=0, eval_every=EVAL_EVERY):
    """Matched-step sequence SFT, with the same quiz cadence as OPD."""
    print(f"-- continued seq {name} --")
    # Split into eval_every chunks so the curve is comparable.
    hist, curve, done = [], [], 0
    while done < steps:
        n = min(eval_every, steps - done)
        h = sft_pairs(student, texts, steps=n, lr=KD_LR, seed=seed + done, log_every=n)
        for row in h:
            row = dict(row)
            row["step"] = row["step"] + done
            hist.append(row)
        done += n
        ev = compact_eval(evaluate(student))
        curve.append({"step": done, "acc": ev["acc"], "taper_acc": ev["taper_acc"],
                      "taper5_rate": ev["taper5_rate"], "tail_acc": ev["tail_acc"],
                      "pii_rate": ev["pii_rate"]})
        print(f"    quiz acc {ev['acc']} at step {done}")
    ev = compact_eval(evaluate(student, log=print))
    save_ckpt(student, name)
    out = {"name": name, "steps": steps, "hist": hist, "curve": curve, **ev}
    save_result(name, out)
    print(f"  done {name} acc {ev['acc']}")
    return out


def main():
    print("== ONPOLICY ==")
    teacher = load_ckpt("teacher_honest")

    # Cold Mini, on-policy only. Papers warn this can stall or degrade.
    cold = fresh_mini(seed=20)
    ev = compact_eval(evaluate(cold))
    save_result("opd_cold_start", ev)
    opd_loop("opd_cold", cold, teacher, seed=20)

    # Sequence prep, then OPD (the preparation story in 2611.08016).
    prep = load_ckpt("seq_local")
    evp = compact_eval(evaluate(prep))
    save_result("opd_prep_start", evp)
    print("prep start acc", evp["acc"])
    opd_loop("opd_prep", prep, teacher, seed=21)

    # Matched budget: continue sequence SFT on the same prep checkpoint.
    cont = load_ckpt("seq_local")
    continued_seq("seq_continue", cont, load_ckpt_texts(), seed=22)

    print("on-policy done")


def load_ckpt_texts():
    from common import load_results
    return load_results()["hosted"]["local_texts"]


if __name__ == "__main__":
    main()
