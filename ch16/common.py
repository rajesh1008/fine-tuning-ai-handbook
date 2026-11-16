"""Shared helpers for the Chapter 16 lab: same model and Scribe data as Chapter 15, cached runs."""
import json, sys, os, math, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
RES = ROOT / "ch16" / "results.json"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, MB, ACCUM, LR, WARM = 60, 4, 2, 1e-3, 6

def results():
    return json.loads(RES.read_text()) if RES.exists() else {}

def cached(key, fn):
    r = results()
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s)
        lines.append(s)
    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v

def evaluate(model, tok, log, n=len(TEST)):
    model.eval()
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in TEST[:n]])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, TEST)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    return s, outs

def run(log, n=512, lr=LR, sched="cosine", warmup=WARM, mb=MB, accum=ACCUM,
        steps=STEPS, wd=0.0, clip=1.0, seed=0, optim="adamw", scale="token",
        peft_config=None, early=None, trace=None, on_step=None, curve=0):
    model, tok = sft.load(BASE)
    ds = sft.dataset(tok, [scribe.messages(e) for e in TRAIN[:n]])
    points = []
    def hook(step, rec, model_):
        if curve and step % curve == 0:
            sc, _ = evaluate(model_, tok, lambda x: None, 32)
            model_.train()
            points.append((step, sc["all"], sc["format"], rec["loss"]))
            log(f"  step {step:3d}  all-fields {sc['all']:.3f}  format {sc['format']:.3f}  loss {rec['loss']:.3f}")
        return False
    user_hook = on_step
    def combined(step, rec, model_):
        hook(step, rec, model_)
        return user_hook(step, rec, model_) if user_hook else False
    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=steps, mb=mb, accum=accum, lr=lr, warmup=warmup,
        sched=sched, wd=wd, clip=clip, seed=seed, optim=optim, scale=scale,
        early=early, trace=trace, peft_config=peft_config,
        on_step=combined if (curve or user_hook) else None)
    n_tr, frac = sft.trainable(model)
    sb = hp.state_bytes(opt)
    log(f"trainable {n_tr:,} ({100 * frac:.1f}%)  steps {hist[-1]['step']}  {secs:.0f}s  "
        f"optim_state {sb:,} bytes  scale {scale}  optim {optim}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    log("lr   " + " ".join(f"{h['step']}:{h['lr']:.2e}" for h in hist))
    log("grad " + " ".join(f"{h['step']}:{h['grad']:.2f}" for h in hist))
    s, outs = evaluate(model, tok, log)
    log("sample: " + repr(outs[0][0][:160]))
    return {"score": s, "hist": hist, "secs": round(secs), "trainable": n_tr,
            "optim_bytes": sb, "curve": points, "samples": [o[0] for o in outs[:4]],
            "stopped_at": getattr(early, "stopped_at", None)}
