"""First attempt: fine-tune Scribe on the packaged decoder notes (a triage corpus). This is the failure."""
import json
from pathlib import Path
from common import (BASE, ROOT, cached, drop_model, evaluate, load_split, sft, hp,
                    wrap_lora, adapter_l2, peft_trainable, ART, MB, ACCUM, WARM, STEPS, R, ALPHA)
from kiln.train import monitor
from kiln import scribe

# Re-import ROOT correctly
from kiln import ROOT as KROOT
NOTES = KROOT / "data" / "juniper_notes_v1" / "decoder_train.jsonl"


def triage_rows(n=512):
    rows = []
    for line in NOTES.read_text().splitlines():
        if not line.strip():
            continue
        m = json.loads(line)["messages"]
        rows.append({"messages": m, "dictation": m[1]["content"], "record": m[2]["content"]})
        if len(rows) >= n:
            break
    return rows


def main(log):
    """Train LoRA on triage labels, then grade the model on the SOAP test set."""
    soap_test = load_split("test")
    rows = triage_rows(512)
    log(f"first-attempt train rows {len(rows)}  task triage  sample label {rows[0]['record']!r}")
    model, tok = sft.load(BASE)
    n_wrap, n_tr, frac = wrap_lora(model, r=R, alpha=ALPHA, qlora=False)
    ds = sft.dataset(tok, [r["messages"] for r in rows], keep_eos=True)
    model, hist, secs, opt = hp.train(
        model, tok, ds, lambda s: None, steps=40, mb=MB, accum=ACCUM, lr=3e-3,
        warmup=WARM, sched="cosine", wd=0.0, clip=1.0, seed=0, optim="adamw",
        scale="token")
    log(f"trainable {n_tr:,} ({100 * frac:.2f}%)  steps {hist[-1]['step']}  {secs:.0f}s  lr 0.003  task triage")
    log("loss " + " ".join(f"{h['step']}:{h['loss']:.3f}" for h in hist))
    # Grade on the SOAP test set: this is what would have shipped if nobody had checked the labels.
    score, outs, grades = evaluate(model, tok, soap_test, log)
    log("sample: " + repr(outs[0][0][:200]))
    log("gold:   " + repr(soap_test[0]["record"][:200]))
    # Also grade against the triage task, to show the run did learn something.
    triage_hold = triage_rows(64)
    # Those 64 overlap the 512; use the packaged decoder test instead.
    dec_test = []
    p = KROOT / "data" / "juniper_notes_v1" / "decoder_test.jsonl"
    for line in p.read_text().splitlines():
        m = json.loads(line)["messages"]
        dec_test.append({"dictation": m[1]["content"], "record": m[2]["content"]})
        if len(dec_test) >= 64:
            break
    # Custom accuracy for one-word labels.
    model.eval()
    preds = sft.generate(model, tok, [m for m in
        [json.loads(l)["messages"][:2] for l in p.read_text().splitlines() if l.strip()][:64]])
    labels = [json.loads(l)["messages"][2]["content"].strip()
              for l in p.read_text().splitlines() if l.strip()][:64]
    exact = sum(pred[0].strip().split()[0].lower() == gold.lower() if pred[0].strip() else 0
                for pred, gold in zip(preds, labels)) / 64
    log(f"triage exact-first-token {exact:.3f}  sample {preds[0][0]!r}  gold {labels[0]!r}")
    delta = adapter_l2(model)
    run = {"hist": hist, "vocab_size": len(tok), "peft": True, "adapter_delta": delta,
           "train_template": tok.chat_template, "infer_template": tok.chat_template,
           "overlap_frac": 0.0, "overlap_n": 0, "accum": ACCUM}
    alerts = monitor.inspect(run)
    log("monitor " + (", ".join(a.line() for a in alerts) if alerts else "quiet"))
    ART.mkdir(parents=True, exist_ok=True)
    # Keep one sample and the scores; do not ship this adapter.
    out = {"score": score, "secs": round(secs, 1), "trainable": n_tr, "frac": frac,
           "hist": hist, "adapter_l2": delta, "triage_exact": exact,
           "sample": outs[0][0], "gold": soap_test[0]["record"],
           "triage_sample": preds[0][0], "alerts": [a.line() for a in alerts],
           "n_train": len(rows), "steps": hist[-1]["step"]}
    drop_model(model)
    return out


if __name__ == "__main__":
    print("== first-attempt (triage notes as Scribe targets) ==")
    cached("first_wrong_task", main)
