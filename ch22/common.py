"""Shared helpers for the Chapter 22 lab: Pythia-14M Juno Scribe adapters, CPU only."""
import gc, json, os, sys, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.peft import ALL_LINEAR, apply_lora, apply_qlora, trainable
from kiln.artefact import fingerprint, BASE_REV
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(1)

RES = ROOT / "ch22" / "results.json"
ART = ROOT / "ch22" / "artifacts"
HUB = ROOT / "ch22" / "local_hub"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, N_TRAIN, N_EVAL, MB, ACCUM = 16, 128, 16, 4, 2
LR_LORA, WARM, CLIP = 3e-3, 3, 1.0
R, ALPHA = 16, 32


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


def release(*objs):
    for o in objs:
        del o
    gc.collect()


def clone_base():
    return sft.load(BASE)


def probe_text(tok):
    return tok.apply_chat_template(scribe.messages(TEST[0], False),
                                   add_generation_prompt=True, tokenize=False)


def evaluate(model, tok, log, n=N_EVAL):
    model.eval()
    outs = sft.generate(model, tok, [scribe.messages(e, False) for e in TEST[:n]])
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, TEST[:n])]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new_tokens"] = round(sum(o[1] for o in outs) / len(outs), 1)
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    log("sample: " + repr(outs[0][0][:200]))
    return s, outs[0][0]


def train_adapter(log, kind="LORA"):
    """Short CPU Scribe run: 16 steps, 128 notes, LoRA or QLoRA at rank 16."""
    torch.manual_seed(0)
    model, tok = clone_base()
    fp = fingerprint(model)
    log(f"base fingerprint {fp}")
    log(f"base revision {BASE_REV}")
    if kind == "QLORA":
        n = apply_qlora(model, ALL_LINEAR, r=R, alpha=ALPHA)
        log(f"qlora wrapped {n} modules  r {R}  alpha {ALPHA}")
        lr = LR_LORA
    else:
        n = apply_lora(model, ALL_LINEAR, r=R, alpha=ALPHA)
        log(f"lora wrapped {n} modules  r {R}  alpha {ALPHA}")
        lr = LR_LORA
    convs = [scribe.messages(e) for e in TRAIN[:N_TRAIN]]
    ds = sft.dataset(tok, convs)
    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=STEPS, mb=MB, accum=ACCUM, lr=lr,
        warmup=WARM, sched="cosine", seed=0, clip=CLIP)
    n_tr, frac = trainable(model)
    log(f"trainable {n_tr:,} ({100 * frac:.4f}%)  steps {hist[-1]['step']}  {secs:.0f}s  lr {lr}  kind {kind}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    sc, sample = evaluate(model, tok, log)
    training = dict(
        name=f"juno-scribe-{'qlora' if kind=='QLORA' else 'lora'}-r{R}",
        kind=kind, steps=STEPS, lr=lr, mb=MB, accum=ACCUM, n_train=N_TRAIN,
        n_eval=N_EVAL, seed=0, warmup=WARM, r=R, lora_alpha=ALPHA,
        base_name=BASE, base_revision=BASE_REV, base_fingerprint=fp,
        scores=sc, secs=round(secs), trainable=n_tr, frac=round(frac, 6),
        intended_use="Juno Scribe: turn a veterinary dictation into a four-line SOAP record. Lab artefact only, trained on synthetic Juniper notes.",
        out_of_scope="Not for clinical use. The base model is EleutherAI/pythia-14m, a 14M-parameter research checkpoint. This adapter was trained for 16 CPU steps.",
        licence="Adapter code and weights: MIT. Base model (EleutherAI/pythia-14m): Apache-2.0.",
    )
    return model, tok, training, hist, sample
