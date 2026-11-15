"""Shared helpers for the Chapter 15 lab: one model, one dataset, cached runs on two CPU threads."""
import json, sys, os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft
sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(2)                     # the box is shared: two threads, no more
RES = ROOT / "ch15" / "results.json"
OUT = "/tmp/kiln_ch15"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()

def results(): return json.loads(RES.read_text()) if RES.exists() else {}

def cached(key, fn):
    """Run fn(log) once; store its log lines and return value. Reprint on later runs."""
    r = results()
    if key in r:
        for l in r[key]["log"]: print(l)
        return r[key]["value"]
    lines = []
    def log(s): print(s); lines.append(s)
    v = fn(log)
    r = results(); r[key] = {"log": lines, "value": v}; RES.write_text(json.dumps(r, indent=1))
    return v

# [listing: evaluate]
def evaluate(model, tok, log, n=len(TEST)):
    model.eval()
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in TEST[:n]])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, TEST)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    return s, outs
# [/listing]

# [listing: curve]
from transformers import TrainerCallback
class EvalEvery(TrainerCallback):
    """Score the held-out set every k optimiser steps, so one run gives a learning curve."""
    def __init__(self, tok, k, log, n=32): self.tok, self.k, self.log, self.n, self.points = tok, k, log, n, []
    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step % self.k == 0:
            s, _ = evaluate(model, self.tok, lambda x: None, self.n); model.train()
            seen = state.global_step * args.per_device_train_batch_size * args.gradient_accumulation_steps
            self.points.append((seen, s["all"], s["format"]))
            self.log(f"  step {state.global_step:3d}  examples seen {seen:4d}  all-fields {s['all']:.3f}  format {s['format']:.3f}")
# [/listing]

def run(log, n=512, mode="full", keep_eos=True, peft_config=None, name=BASE, curve=0, **over):
    model, tok = sft.load(name)
    if mode.startswith("top"): sft.freeze_all_but_top(model, int(mode[3:]))
    convs = [scribe.messages(e) for e in TRAIN[:n]]
    ds = sft.dataset(tok, convs, keep_eos)
    cbs = [EvalEvery(tok, curve, log)] if curve else []
    model, hist, secs = sft.train(model, tok, ds, sft.config(OUT, **over), peft_config, cbs)
    n_tr, frac = sft.trainable(model)
    log(f"trainable {n_tr:,} ({100 * frac:.1f}%)  examples {n}  steps {hist[-1][0]}  {secs:.0f}s")
    log("loss " + " ".join(f"{s}:{l:.3f}" for s, l in hist))
    s, outs = evaluate(model, tok, log)
    log("sample: " + repr(outs[0][0][:160]))
    return {"score": s, "hist": hist, "secs": round(secs), "trainable": n_tr,
            "curve": cbs[0].points if cbs else [], "samples": [o[0] for o in outs[:4]]}
