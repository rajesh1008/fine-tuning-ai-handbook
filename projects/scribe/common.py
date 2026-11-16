"""Shared helpers for the Juno Scribe case study: one model, one SOAP split, cached runs."""
import gc, json, os, sys, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from pathlib import Path
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.peft import ALL_LINEAR, apply_lora, apply_qlora, trainable as peft_trainable, merge_all, unmerge_all
from kiln.artefact import fingerprint, BASE_REV
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
DATA = HERE / "data"
ART = HERE / "artifacts"
CACHE = HERE / "cache"
BASE = "EleutherAI/pythia-14m"
# Best LoRA recipe from Chapters 16 and 18: rank 8, alpha 32, lr 3e-3, cosine, 6-step warm-up.
R, ALPHA, LR_SHIP, LR_FIRST, STEPS, WARM, MB, ACCUM = 8, 32, 3e-3, 1e-3, 60, 6, 4, 2


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_result(key, value, log_lines):
    r = results()
    r[key] = {"log": log_lines, "value": value}
    RES.write_text(json.dumps(r, indent=1))
    return value


def cached(key, fn):
    """Run fn(log) once; store its log lines and return value. Reprint on later runs."""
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
    return save_result(key, v, lines)


def load_split(name):
    path = DATA / f"{name}.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [{"dictation": r["dictation"], "record": r["record"]} for r in rows]


def drop_model(model=None):
    if model is not None:
        del model
    gc.collect()


# [listing: evaluate]
def evaluate(model, tok, rows, log, n=None):
    """Grade greedy SOAP records: format, per-field exact match, stop rate."""
    model.eval()
    rows = rows[:n] if n else rows
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in rows])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, rows)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    return s, outs, g
# [/listing]


def adapter_l2(model):
    tot = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad:
            tot += float(p.detach().float().pow(2).sum())
    return tot ** 0.5


def wrap_lora(model, r=R, alpha=ALPHA, qlora=False):
    if qlora:
        n = apply_qlora(model, ALL_LINEAR, r=r, alpha=alpha)
    else:
        n = apply_lora(model, ALL_LINEAR, r=r, alpha=alpha)
    n_tr, frac = peft_trainable(model)
    return n, n_tr, frac


def train_adapter(log, rows, lr, steps=STEPS, r=R, alpha=ALPHA, qlora=False,
                  seed=0, name="run"):
    """Train a from-scratch LoRA or QLoRA adapter with the Chapter 16 loop."""
    model, tok = sft.load(BASE)
    fp = fingerprint(model)
    n_wrap, n_tr, frac = wrap_lora(model, r=r, alpha=alpha, qlora=qlora)
    convs = [scribe.messages(e) for e in rows]
    ds = sft.dataset(tok, convs, keep_eos=True)
    def log_step(s):
        pass
    model, hist, secs, opt = hp.train(
        model, tok, ds, log_step, steps=steps, mb=MB, accum=ACCUM, lr=lr,
        warmup=WARM, sched="cosine", wd=0.0, clip=1.0, seed=seed, optim="adamw",
        scale="token")
    log(f"trainable {n_tr:,} ({100 * frac:.2f}%)  wrapped {n_wrap}  examples {len(rows)}  "
        f"steps {hist[-1]['step']}  {secs:.0f}s  lr {lr}  r={r}  {'qlora' if qlora else 'lora'}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    log("grad " + " ".join(f"{h['step']}:{h['grad']:.2f}" for h in hist if 'grad' in h))
    delta = adapter_l2(model)
    log(f"adapter_l2 {delta:.4f}")
    return model, tok, {"hist": hist, "secs": round(secs, 1), "trainable": n_tr,
                        "frac": frac, "wrapped": n_wrap, "adapter_l2": delta,
                        "lr": lr, "steps": hist[-1]["step"], "r": r, "qlora": qlora,
                        "n_train": len(rows), "name": name, "base_fingerprint": fp}
