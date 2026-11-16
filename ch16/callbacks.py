"""Callback lifecycle on one short run, and early stopping on a held-out score with patience."""
from common import *
from kiln.train import hparams as hp

print("== hooks ==")
def hooks(log):
    trace = hp.Trace()
    # A two-step run is enough to print the hook order of one update.
    v = run(log, steps=2, trace=trace, warmup=1)
    # Print unique hook order for step 1, then the full list of names.
    step1 = [n for n, s in trace.events if s in (0, 1)]
    log("hooks_step1 " + " > ".join(step1))
    log("hooks_all " + " > ".join(f"{n}@{s}" for n, s in trace.events))
    v["hooks_step1"] = step1
    v["hooks_all"] = [(n, s) for n, s in trace.events]
    return v
cached("hooks", hooks)

print("== early-val ==")
def early_val(log):
    stopper = hp.PatienceStop(patience=2)
    scores = []
    from transformers import AutoTokenizer
    from kiln.train.sft import TEMPLATE
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.chat_template is None:
        tok.chat_template = TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    def on_step(step, rec, model):
        if step % 10 != 0:
            return False
        sc, _ = evaluate(model, tok, lambda x: None, 32)
        model.train()
        prev_best = stopper.best
        stop = stopper.check(step, sc["all"])
        scores.append((step, sc["all"], sc["format"], rec["loss"]))
        log(f"  check {step:3d}  all-fields {sc['all']:.3f}  format {sc['format']:.3f}  loss {rec['loss']:.3f}  "
            f"best {stopper.best:.3f}  wait {stopper.wait}")
        return stop
    v = run(log, on_step=on_step)
    v["curve"] = scores
    v["stopped_at"] = stopper.stopped_at
    v["best"] = stopper.best
    log(f"patience stopped_at {stopper.stopped_at}  best_all {stopper.best:.3f}")
    return v
cached("early_val", early_val)
