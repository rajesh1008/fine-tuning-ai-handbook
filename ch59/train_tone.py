"""Train a Pythia-14M Juno Tone LoRA on Chapter 26 chosen client-facing replies.

The historical Juno Tone (Chapters 26–29) is a Wren model and cannot share
EleutherAI/pythia-14m with Scribe. This adapter is a serving stand-in on the
Scribe base so both experts can sit in one bank.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *
from kiln.peft import ALL_LINEAR, apply_lora, trainable as peft_trainable
from kiln.artefact.package import package as write_package, fingerprint, BASE_REV
from kiln.train import hparams as hp


STEPS, MB, ACCUM, LR, WARM, SEED = 120, 4, 2, 3e-3, 12, 0


def run(log):
    rows = unique_tone("train")
    log(f"unique train prompts {len(rows)}  source {TONE_PAIRS}")
    model, tok = sft.load(BASE)
    tmpl = SCRIBE_ART / "chat_template.jinja"
    if tmpl.exists():
        tok.chat_template = tmpl.read_text()
    fp = fingerprint(model)
    n_wrap = apply_lora(model, ALL_LINEAR, r=R, alpha=ALPHA)
    n_tr, frac = peft_trainable(model)
    convs = [tone_messages(r, with_reply=True) for r in rows]
    ds = sft.dataset(tok, convs, keep_eos=True)
    def log_step(s):
        pass
    model, hist, secs, _opt = hp.train(
        model, tok, ds, log_step, steps=STEPS, mb=MB, accum=ACCUM, lr=LR,
        warmup=WARM, sched="cosine", wd=0.0, clip=1.0, seed=SEED, optim="adamw",
        scale="token")
    log(f"trainable {n_tr:,} ({100 * frac:.2f}%)  wrapped {n_wrap}  examples {len(rows)}  "
        f"steps {hist[-1]['step']}  {secs:.0f}s  lr {LR}  r={R} alpha={ALPHA}")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    packed = write_package(
        model, tok, TONE_ART,
        training={"name": "juno-tone-lora-r8", "base_name": BASE,
                  "base_revision": BASE_REV, "base_fingerprint": fp,
                  "steps": hist[-1]["step"], "lr": LR, "seed": SEED,
                  "n_train": len(rows), "mb": MB, "accum": ACCUM, "r": R,
                  "alpha": ALPHA,
                  "intended_use": "Juno Tone stand-in on Pythia-14M: short client-facing replies. Lab artefact only.",
                  "out_of_scope": "Not the historical Wren Tone. Not for clinical use.",
                  "note": "Serving stand-in so Tone and Scribe share one base."},
        include_template=True)
    weight = (TONE_ART / "adapter_model.safetensors").stat().st_size
    log(f"packaged {packed['dir']}  tensors {packed['n_tensors']}  "
        f"adapter_bytes {weight}  total {packed['manifest']['total_bytes']}")
    # Quick held-out peek, dropped before the serving benches.
    peek = unique_tone("test")[:8]
    outs = sft.generate(model, tok, [tone_messages(r, False) for r in peek], max_new=MAX_NEW, bs=8)
    grades = [grade_tone(o[0], r) for o, r in zip(outs, peek)]
    sm = summarise_tone(grades)
    log(f"peek_ok {sm['ok']} no_soap {sm['no_soap']} refuse_safety {sm['refuse_safety']} "
        f"sample {outs[0][0][:160]!r}")
    drop(model)
    return {
        "n_train": len(rows), "steps": hist[-1]["step"], "secs": round(secs, 1),
        "lr": LR, "r": R, "alpha": ALPHA, "trainable": n_tr, "frac": frac,
        "wrapped": n_wrap, "adapter_bytes": weight,
        "total_bytes": packed["manifest"]["total_bytes"],
        "n_tensors": packed["n_tensors"],
        "loss_0": hist[0]["loss"], "final_loss": hist[-1]["loss"],
        "peek": sm, "sample": outs[0][0][:240],
        "base": BASE, "note": "Pythia-14M stand-in; Wren Tone cannot share this base.",
    }


def main():
    cached("train-tone", run)


if __name__ == "__main__":
    main()
