"""Shared helpers for the Chapter 17 lab: Pythia-14M, Juno Scribe, cached runs, measurements."""
import json, sys, os, copy, warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from kiln import ROOT, scribe
from kiln.train import sft, hparams as hp
from kiln.eval import forgetting_battery as fb
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)
RES = ROOT / "ch17" / "results.json"
BASE = "EleutherAI/pythia-14m"
TRAIN, TEST = scribe.splits()
STEPS, MB, ACCUM, LR, WARM = 60, 4, 2, 3e-4, 6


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


def render_scribe(ex, tok, with_answer=True):
    return tok.apply_chat_template(scribe.messages(ex, with_answer), tokenize=False)


def clone_base():
    model, tok = sft.load(BASE)
    frozen, _ = sft.load(BASE)
    frozen.eval()
    for p in frozen.parameters():
        p.requires_grad = False
    return model, tok, frozen


def measure(model, tok, frozen, log, n_scribe=64, tag=""):
    """Scribe score, forgetting battery, KL on Scribe and on general text, layer deltas."""
    plain = fb.as_plain(model)
    sc, outs = evaluate(plain, tok, log, n_scribe)
    bat = fb.score(plain, tok)
    dlt = fb.forget(results().get("base", {}).get("value", {}).get("battery") or fb.score(frozen, tok, include_bleed=True), bat)
    # If base is already cached, use that battery so mid-run comparisons stay consistent.
    base_bat = None
    r = results()
    if "base" in r:
        base_bat = r["base"]["value"]["battery"]
        dlt = fb.forget(base_bat, bat)
    kl_scribe = fb.mean_kl(plain, frozen, tok, [render_scribe(e, tok, True) for e in TRAIN[:32]])
    kl_gen = fb.mean_kl(plain, frozen, tok, fb.GENERAL[:32])
    rows, groups = fb.layer_deltas(plain, frozen)
    names = ["gpt_neox.embed_in.weight", "lm_head.weight"] + [
        f"gpt_neox.layers.{i}.attention.query_key_value.weight" for i in range(6)
    ] + [f"gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight" for i in range(6)]
    en = fb.matrix_energy(plain, frozen, names)
    log(f"{tag}battery loss_general {bat['loss_general']}  loss_vet {bat['loss_vet']}  "
        f"choice {bat.get('choice_acc', 0)}  cloze {bat['cloze_acc']}  bleed {bat.get('bleed', 0)}")
    log(f"{tag}forget d_loss_general {dlt['d_loss_general']}  d_choice {dlt.get('d_choice', 0)}  d_bleed {dlt['d_bleed']}")
    log(f"{tag}kl_scribe {kl_scribe}  kl_general {kl_gen}")
    gline = " ".join(f"{k}:{v['rms']:.5f}" for k, v in groups.items())
    log(f"{tag}rms {gline}")
    return {"score": sc, "battery": bat, "forget": dlt, "kl_scribe": kl_scribe,
            "kl_general": kl_gen, "groups": groups, "energy": en,
            "samples": [o[0] for o in outs[:3]], "bleed_sample": bat.get("bleed_sample", "")}


def train_and_measure(log, n=512, lr=LR, steps=STEPS, peft_config=None,
                      freeze_k=None, snapshots=(), extra=None, seed=0,
                      on_step=None, mix=None):
    """Fine-tune, optionally snapshot measurements, then measure the final model."""
    model, tok, frozen = clone_base()
    convs = [scribe.messages(e) for e in TRAIN[:n]]
    if mix:
        convs = convs + mix
    ds = sft.dataset(tok, convs)
    if freeze_k is not None:
        sft.freeze_all_but_top(model, freeze_k)
    points = []
    snap_set = set(snapshots)

    def hook(step, rec, model_):
        if step in snap_set:
            log(f"  -- snapshot at step {step} --")
            points.append({"step": step, "loss": rec["loss"], **measure(model_, tok, frozen, log, 64, tag="  ")})
            model_.train()
        return on_step(step, rec, model_) if on_step else False

    model, hist, secs, opt = hp.train(
        model, tok, ds, log, steps=steps, mb=MB, accum=ACCUM, lr=lr, warmup=WARM,
        sched="cosine", seed=seed, peft_config=peft_config,
        on_step=hook if (snap_set or on_step) else None)
    n_tr, frac = sft.trainable(model)
    log(f"trainable {n_tr:,} ({100 * frac:.1f}%)  steps {hist[-1]['step']}  {secs:.0f}s  lr {lr}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    final = measure(model, tok, frozen, log, 64, tag="")
    log("sample: " + repr(final["samples"][0][:160]))
    if final.get("bleed_sample"):
        log("bleed-sample: " + repr(final["bleed_sample"][:160]))
    out = {"score": final["score"], "battery": final["battery"], "forget": final["forget"],
           "kl_scribe": final["kl_scribe"], "kl_general": final["kl_general"],
           "groups": final["groups"], "energy": final["energy"],
           "hist": hist, "secs": round(secs), "trainable": n_tr,
           "points": points, "samples": final["samples"],
           "bleed_sample": final["bleed_sample"]}
    if extra:
        out.update(extra(model, tok, frozen, log))
    return out
