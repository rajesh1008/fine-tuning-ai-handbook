"""Shared helpers for the Chapter 18 lab: Pythia-14M, Juno Scribe, from-scratch LoRA, cached runs."""
import json, sys, os, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.peft import (ALL_LINEAR, ATTENTION, apply_lora, apply_vera, make_loraplus,
                       merge_all, unmerge_all, trainable)
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
RES = ROOT / "ch18" / "results.json"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, MB, ACCUM, LR_SFT, LR_LORA, WARM = 60, 4, 2, 3e-4, 3e-3, 6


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


def clone_base():
    model, tok = sft.load(BASE)
    return model, tok


def logits_on(model, tok, text):
    model.eval()
    ids = tok(text, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**ids).logits.float()


def merge_gap(model, tok, text):
    """Max absolute logit difference between the adapter forward and the merged weights."""
    unmerged = logits_on(model, tok, text)
    merge_all(model)
    merged = logits_on(model, tok, text)
    unmerge_all(model)
    return float((unmerged - merged).abs().max())


def train_run(log, r=16, alpha=32, targets=ALL_LINEAR, scale="lora", init="lora",
              lr=LR_LORA, steps=STEPS, seed=0, loraplus=None, use_peft=False,
              use_vera=False, dropout=0.0, extra=None):
    """Fine-tune Scribe with from-scratch LoRA (or PEFT / VeRA / full SFT)."""
    torch.manual_seed(seed)
    model, tok = clone_base()
    convs = [scribe.messages(e) for e in TRAIN[:512]]
    ds = sft.dataset(tok, convs)
    make_opt = None
    kind = "full"
    if use_peft:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                         task_type="CAUSAL_LM", target_modules=list(targets),
                         use_rslora=(scale == "rslora"))
        model = get_peft_model(model, cfg)
        kind = "peft"
    elif use_vera:
        n, _ = apply_vera(model, targets, r=r, alpha=alpha, scale=scale)
        log(f"vera wrapped {n} modules  r {r}  alpha {alpha}")
        kind = "vera"
    elif r is not None:
        n = apply_lora(model, targets, r=r, alpha=alpha, dropout=dropout,
                       scale=scale, init=init)
        log(f"lora wrapped {n} modules  r {r}  alpha {alpha}  scale {scale}  init {init}")
        kind = "lora"
        if loraplus:
            ratio = loraplus
            make_opt = lambda m, ratio=ratio, lr=lr: make_loraplus(m, lr, ratio=ratio)
            kind = "loraplus"
    probe = tok.apply_chat_template(scribe.messages(TEST[0], False),
                                    add_generation_prompt=True, tokenize=False)
    if kind != "full":
        gap0 = merge_gap(model, tok, probe)
        log(f"merge gap at init {gap0:.3e}")
        # also compare to a fresh base at init for the zero-B property
        base, _ = clone_base()
        # after PiSSA the residual+BA still equals W, so this should be tiny too
        # after nonzero_B it should be large
        d0 = float((logits_on(model, tok, probe) - logits_on(base, tok, probe)).abs().max())
        log(f"init vs base max logit diff {d0:.3e}")
        del base
    else:
        gap0 = d0 = 0.0

    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=steps, mb=MB, accum=ACCUM, lr=lr, warmup=WARM,
        sched="cosine", seed=seed, make_optim_fn=make_opt)
    n_tr, frac = trainable(model)
    log(f"trainable {n_tr:,} ({100 * frac:.1f}%)  steps {hist[-1]['step']}  {secs:.0f}s  lr {lr}  kind {kind}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    sc, outs = evaluate(model, tok, log, 64)
    log("sample: " + repr(outs[0][0][:160]))
    gap = 0.0
    if kind != "full":
        gap = merge_gap(model, tok, probe)
        log(f"merge gap after train {gap:.3e}")
    out = {"score": sc, "hist": hist, "secs": round(secs), "trainable": n_tr,
           "frac": round(frac, 6), "gap_init": gap0, "gap_train": gap,
           "init_vs_base": d0 if kind != "full" else 0.0,
           "sample": outs[0][0], "r": r, "alpha": alpha, "lr": lr,
           "scale": scale, "init": init, "kind": kind, "targets": list(targets) if targets else []}
    if extra:
        out.update(extra(model, tok, log))
    return out
