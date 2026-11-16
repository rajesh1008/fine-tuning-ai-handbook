"""fp16 weights and grads with no loss scaler: a classic way to get a non-finite loss."""
import math, random, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (ACCUM, CLIP, LR, MB, N_TRAIN, STEPS, TRAIN, VOCAB, WARM,
                    alerts_log, cached, compact, format_hist, make_batches,
                    new_model, release, run_scribe, tokenise_rows, train_loop)
from kiln.train import hparams as hp


def broken(log):
    """Cast the model to fp16 and train with the usual recipe, no GradScaler."""
    log("== nan ==")
    seed = 0
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model()
    model = model.to(dtype=torch.float16)
    rows = tokenise_rows(tok, TRAIN[:N_TRAIN])
    batches = make_batches(rows, tok.pad_token_id, MB, STEPS, ACCUM, seed=seed)
    opt = hp.make_optim(model, "adamw", LR, 0.0)
    hist, _ = train_loop(model, opt, batches, start=0, n_steps=STEPS, total=STEPS,
                         lr=LR, warmup=WARM, sched="cosine", clip=CLIP,
                         scale="token", accum=ACCUM, stop_nonfinite=True)
    loss_s, lr_s, grad_s = format_hist(hist)
    log("loss " + loss_s)
    log("lr   " + lr_s)
    log("grad " + grad_s)
    first_nf = None
    for h in hist:
        v = h.get("loss")
        if v is None or not math.isfinite(float(v)):
            first_nf = h["step"]
            break
    log(f"first non-finite step {first_nf}  hist_len {len(hist)}  dtype float16  scaler none")
    run = dict(title="nan", hist=compact(hist), steps=STEPS, mb=MB, accum=ACCUM,
               lr=LR, scale="token", clip=CLIP, peft=False, vocab_size=VOCAB,
               n_train=N_TRAIN, dtype="float16", scaler=False,
               finite=first_nf is None,
               first_loss=next((float(h["loss"]) for h in hist
                                if h.get("loss") is not None and math.isfinite(float(h["loss"]))), None),
               last_loss=None if first_nf is not None else (float(hist[-1]["loss"]) if hist else None),
               first_nonfinite_step=first_nf)
    run["alerts"] = alerts_log(log, run)
    release(model, opt, batches, rows)
    return run


def fixed(log):
    # The fix is the fp32 recipe; run.py reuses the healthy cache when present.
    return run_scribe(log, title="nan-fix")


if __name__ == "__main__":
    cached("nan", broken)
    cached("nan-fix", fixed)
