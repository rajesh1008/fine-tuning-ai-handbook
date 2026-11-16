"""Shared helpers for the Chapter 19 lab: Pythia-14M, Juno Scribe, QLoRA and the PEFT family."""
import json, sys, os, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.peft import (
    ALL_LINEAR, apply_lora, apply_qlora, apply_dora, apply_ia3, apply_prefix,
    apply_prompt, apply_vera, freeze_all_but_layers, spectrum_select, trainable,
    memory_report, GaLoreAdamW,
)
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
RES = ROOT / "ch19" / "results.json"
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


def train_run(log, kind="lora", r=16, alpha=32, lr=None, steps=STEPS, seed=0,
              qkind="nf4", block=64, double=True, broken=False, prompt_tokens=16,
              prefix_len=16, lisa_k=2, spectrum_k=3, galore_rank=32, extra=None):
    """Fine-tune Scribe with one method from the PEFT family, or with full SFT."""
    torch.manual_seed(seed)
    model, tok = clone_base()
    convs = [scribe.messages(e) for e in TRAIN[:512]]
    ds = sft.dataset(tok, convs)
    make_opt = None
    if lr is None:
        lr = LR_SFT if kind in ("full", "lisa", "spectrum", "galore") else LR_LORA
    probe = tok.apply_chat_template(scribe.messages(TEST[0], False),
                                    add_generation_prompt=True, tokenize=False)
    d0 = 0.0
    picked = None
    if kind == "full":
        pass
    elif kind == "lora":
        n = apply_lora(model, ALL_LINEAR, r=r, alpha=alpha)
        log(f"lora wrapped {n} modules  r {r}  alpha {alpha}")
    elif kind == "qlora":
        n = apply_qlora(model, ALL_LINEAR, r=r, alpha=alpha, kind=qkind, block=block,
                        double=double, broken=broken)
        log(f"qlora wrapped {n} modules  r {r}  kind {qkind}  block {block}  double {double}  broken {broken}")
    elif kind == "dora":
        n = apply_dora(model, ALL_LINEAR, r=r, alpha=alpha, quantized=False)
        log(f"dora wrapped {n} modules  r {r}  alpha {alpha}")
    elif kind == "qdora":
        n = apply_dora(model, ALL_LINEAR, r=r, alpha=alpha, quantized=True,
                       kind=qkind, block=block, double=double, broken=broken)
        log(f"qdora wrapped {n} modules  r {r}  kind {qkind}  double {double}")
    elif kind == "ia3":
        n = apply_ia3(model)
        log(f"ia3 wrapped {n} modules")
    elif kind == "prompt":
        model = apply_prompt(model, n_tokens=prompt_tokens, seed=seed)
        log(f"prompt tuning  tokens {prompt_tokens}")
    elif kind == "prefix":
        n = apply_prefix(model, prefix_len=prefix_len)
        log(f"prefix tuning  layers {n}  prefix_len {prefix_len}")
    elif kind == "lisa":
        # start with k random layers unfrozen; the callback rotates them
        import random
        rng = random.Random(seed)
        layers = list(range(model.config.num_hidden_layers))
        picked = rng.sample(layers, lisa_k)
        freeze_all_but_layers(model, picked)
        log(f"lisa first layers {picked}  k {lisa_k}")
        # Keep every block in the optimiser so a later rotation can be trained.
        def make_lisa(m, lr=lr):
            params = [p for layer in m.gpt_neox.layers for p in layer.parameters()]
            return torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
        make_opt = make_lisa
        def on_rotate(step, rec, model, rng=rng, layers=layers, k=lisa_k):
            if step % 8 == 0 and step < steps:
                picked[:] = rng.sample(layers, k)
                freeze_all_but_layers(model, picked)
                log(f"  lisa rotate at step {step} -> {picked}")
            return False
    elif kind == "spectrum":
        picked, scores = spectrum_select(model, keep=spectrum_k)
        freeze_all_but_layers(model, picked)
        log("spectrum snr " + " ".join(f"{i}:{s:.3f}" for i, s in scores))
        log(f"spectrum keep {picked}")
    elif kind == "galore":
        make_opt = lambda m, lr=lr, rank=galore_rank: GaLoreAdamW(
            m.named_parameters(), lr=lr, rank=rank, gap=32)
        log(f"galore full weights  rank {galore_rank}  lr {lr}")
    else:
        raise ValueError(kind)

    if kind not in ("full", "lisa", "spectrum", "galore"):
        try:
            base, _ = clone_base()
            d0 = float((logits_on(model, tok, probe) - logits_on(base, tok, probe)).abs().max())
            log(f"init vs base max logit diff {d0:.3e}")
            del base
        except Exception as e:
            log(f"init vs base failed: {type(e).__name__}: {e}")
            d0 = None

    on_step = on_rotate if kind == "lisa" else None
    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=steps, mb=MB, accum=ACCUM, lr=lr, warmup=WARM,
        sched="cosine", seed=seed, make_optim_fn=make_opt, on_step=on_step)
    n_tr, frac = trainable(model)
    mem = memory_report(model, opt)
    log(f"trainable {n_tr:,} ({100 * frac:.2f}%)  steps {hist[-1]['step']}  {secs:.0f}s  lr {lr}  kind {kind}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    log("memory_bytes " + " ".join(f"{k}={v}" for k, v in mem.items()))
    log(f"memory_train_mb {mem['total_train'] / (1024 ** 2):.3f}")
    sc, outs = evaluate(model, tok, log, 64)
    log("sample: " + repr(outs[0][0][:160]))
    out = {"score": sc, "hist": hist, "secs": round(secs), "trainable": n_tr,
           "frac": round(frac, 6), "init_vs_base": d0, "sample": outs[0][0],
           "r": r, "alpha": alpha, "lr": lr, "kind": kind, "mem": mem,
           "qkind": qkind, "block": block, "double": double, "broken": broken,
           "picked": picked}
    if extra:
        out.update(extra(model, tok, log))
    return out
