"""Three variations: a resume that forgot the optimiser, a prompt-mask leak,
and a monitor threshold that misses the spike."""
import math, random, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ACCUM, CLIP, LR, MB, N_TRAIN, STEPS, TRAIN, WARM,
                    cached, compact, format_hist, make_batches, new_model,
                    release, restore, results, run_scribe, snapshot,
                    tokenise_rows, train_loop)
from kiln.train import hparams as hp
from kiln.train.monitor import inspect, kinds_fired


def forgot_opt(log):
    log("== forgot-opt ==")
    seed = 0
    # Rebuild the step-8 checkpoint the same way checkpoint_resume.py does,
    # then resume twice: once honestly, once with fresh Adam moments.
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model()
    rows = tokenise_rows(tok, TRAIN[:N_TRAIN])
    batches = make_batches(rows, tok.pad_token_id, MB, STEPS, ACCUM, seed=seed)
    opt = hp.make_optim(model, "adamw", LR, 0.0)
    train_loop(model, opt, batches, start=0, n_steps=8, total=STEPS, lr=LR,
               warmup=WARM, sched="cosine", clip=CLIP, scale="token", accum=ACCUM)
    snap = snapshot(model, opt, 8)

    restore(model, opt, snap, load_opt=True, load_rng=True)
    hist_ok, _ = train_loop(model, opt, batches, start=8, n_steps=8, total=STEPS,
                            lr=LR, warmup=WARM, sched="cosine", clip=CLIP,
                            scale="token", accum=ACCUM)

    # Fresh model + opt, load weights only, continue from step 8.
    release(model, opt)
    random.seed(seed)
    torch.manual_seed(seed)
    model, tok = new_model()
    opt = hp.make_optim(model, "adamw", LR, 0.0)
    restore(model, opt, snap, load_opt=False, load_rng=True)
    hist_bad, _ = train_loop(model, opt, batches, start=8, n_steps=8, total=STEPS,
                             lr=LR, warmup=WARM, sched="cosine", clip=CLIP,
                             scale="token", accum=ACCUM)
    loss_ok, _, _ = format_hist(hist_ok)
    loss_bad, _, _ = format_hist(hist_bad)
    log("honest resume loss " + loss_ok)
    log("forgot-opt   loss " + loss_bad)
    diffs = [abs(float(a["loss"]) - float(b["loss"]))
             for a, b in zip(hist_ok, hist_bad)
             if a.get("loss") is not None and b.get("loss") is not None]
    max_abs = max(diffs) if diffs else None
    log(f"max abs loss diff vs honest resume {max_abs:.6e}")
    out = dict(honest=compact(hist_ok), forgot=compact(hist_bad),
               max_abs_loss_diff=max_abs)
    release(model, opt, batches, rows, snap)
    return out


def prompt_mask(log):
    # Train with every token graded, including the prompt, then compare the
    # logged loss to a completion-only reread of the same steps.
    return run_scribe(log, title="prompt-mask", mask="all", do_eval=True)


def spike_threshold(log):
    log("== spike-threshold ==")
    r = results()
    spike = r["loss-spike"]["value"]
    tight = inspect(spike, spike_factor=2.5)
    loose = inspect(spike, spike_factor=10.0)
    log("factor 2.5 fired " + (",".join(kinds_fired(tight)) or "none"))
    log("factor 10  fired " + (",".join(kinds_fired(loose)) or "none"))
    for a in tight:
        log(f"  2.5  {a.line()}")
    for a in loose:
        log(f"  10   {a.line()}")
    return dict(tight=[a.kind for a in tight], loose=[a.kind for a in loose],
                tight_n=len(tight), loose_n=len(loose))


def main():
    cached("forgot-opt", forgot_opt)
    cached("prompt-mask", prompt_mask)
    cached("spike-threshold", spike_threshold)


if __name__ == "__main__":
    main()
