"""Train 16 steps, snapshot at step 8, resume, and check that the losses match."""
import math, random, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ACCUM, BASE, CLIP, LR, MB, N_TRAIN, STEPS, TRAIN, WARM,
                    cached, compact, format_hist, make_batches, new_model,
                    release, restore, snapshot, tokenise_rows, train_loop)
from kiln.train import hparams as hp


def _run(log, start, n_steps, model, opt, batches, total=STEPS, lr=LR,
         warmup=WARM, clip=CLIP):
    return train_loop(model, opt, batches, start=start, n_steps=n_steps,
                      total=total, lr=lr, warmup=warmup, sched="cosine",
                      clip=clip, scale="token", accum=ACCUM)


def compare(log):
    log("== checkpoint-resume ==")
    seed = 0
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model()
    rows = tokenise_rows(tok, TRAIN[:N_TRAIN])
    batches = make_batches(rows, tok.pad_token_id, MB, STEPS, ACCUM, seed=seed)
    opt = hp.make_optim(model, "adamw", LR, 0.0)
    hist_a, _ = _run(log, 0, STEPS, model, opt, batches)
    loss_s, lr_s, grad_s = format_hist(hist_a)
    log("continuous loss " + loss_s)
    log("continuous grad " + grad_s)

    # Independent resume: fresh process state, load a snapshot taken at step 8
    # of a *second* run that stops there. First, rebuild the snapshot honestly.
    release(model, opt)
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model()
    rows = tokenise_rows(tok, TRAIN[:N_TRAIN])
    batches = make_batches(rows, tok.pad_token_id, MB, STEPS, ACCUM, seed=seed)
    opt = hp.make_optim(model, "adamw", LR, 0.0)
    hist_b1, _ = _run(log, 0, 8, model, opt, batches)
    snap = snapshot(model, opt, 8)
    log(f"saved checkpoint at step {snap['step']}  "
        f"tensors {len(snap['model'])}  opt_groups {len(snap['opt']['param_groups'])}")

    # Pretend the process died. Restore and continue to step 16.
    restore(model, opt, snap, load_opt=True, load_rng=True)
    hist_b2, _ = _run(log, 8, 8, model, opt, batches)
    hist_b = hist_b1 + hist_b2
    loss_s, _, grad_s = format_hist(hist_b)
    log("resumed   loss " + loss_s)

    diffs = []
    for a, b in zip(hist_a, hist_b):
        la, lb = a.get("loss"), b.get("loss")
        if la is None or lb is None:
            diffs.append(float("inf"))
            continue
        diffs.append(abs(float(la) - float(lb)))
    max_abs = max(diffs) if diffs else float("inf")
    # json-safe
    if not math.isfinite(max_abs):
        log("max abs loss diff non-finite")
        max_report = None
        identical = False
    else:
        log(f"max abs loss diff {max_abs:.6e}  steps compared {len(diffs)}")
        max_report = max_abs
        identical = max_abs == 0.0
    log(f"identical {str(identical).lower()}")
    out = dict(continuous=compact(hist_a), resumed=compact(hist_b),
               max_abs_loss_diff=max_report, identical=identical,
               ckpt_step=8, steps=STEPS)
    release(model, opt, batches, rows, snap)
    return out


def main():
    cached("checkpoint-resume", compare)


if __name__ == "__main__":
    main()
