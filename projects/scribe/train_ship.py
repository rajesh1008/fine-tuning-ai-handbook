"""Train the shipped LoRA (best recipe), a wrong-learning-rate control, and a CPU QLoRA counterpart."""
from common import (BASE, cached, drop_model, evaluate, load_split, train_adapter,
                    ART, R, ALPHA, LR_SHIP, LR_FIRST, STEPS, sft)
from kiln.artefact.package import package as write_package, BASE_REV
from kiln.train import monitor
from kiln import scribe


def _monitor(model, tok, hist, overlap_frac, overlap_n, log):
    run = {"hist": hist, "vocab_size": len(tok), "peft": True,
           "adapter_delta": hist and float("nan"),  # filled below if we have the model
           "train_template": tok.chat_template, "infer_template": tok.chat_template,
           "overlap_frac": overlap_frac, "overlap_n": overlap_n, "accum": 2}
    # adapter_delta is set by the caller when known
    return run


def _finish(log, model, tok, meta, rows_test, overlap, key, package_dir=None):
    score, outs, grades = evaluate(model, tok, rows_test, log)
    log("sample: " + repr(outs[0][0][:200]))
    meta["adapter_delta"] = meta.get("adapter_l2", 0.0)
    run = {"hist": meta["hist"], "vocab_size": len(tok), "peft": True,
           "adapter_delta": meta["adapter_l2"], "train_template": tok.chat_template,
           "infer_template": tok.chat_template, "overlap_frac": overlap["frac"],
           "overlap_n": overlap["n"], "accum": 2}
    alerts = monitor.inspect(run)
    log("monitor " + (", ".join(a.line() for a in alerts) if alerts else "quiet"))
    packed = None
    if package_dir is not None:
        ART.mkdir(parents=True, exist_ok=True)
        packed = write_package(
            model, tok, package_dir,
            training={"name": package_dir.name, "base_name": BASE,
                      "base_revision": BASE_REV,
                      "base_fingerprint": meta.get("base_fingerprint"),
                      "steps": meta["steps"], "lr": meta["lr"], "seed": 0,
                      "n_train": meta["n_train"], "mb": 4, "accum": 2,
                      "r": meta["r"], "scores": score,
                      "intended_use": "Juno Scribe: turn a veterinary dictation into a four-line SOAP record. Lab artefact only.",
                      "out_of_scope": "Not for clinical use. The base model is a 14M-parameter research checkpoint."},
            include_template=True)
        log(f"packaged {packed['dir']}  tensors {packed['n_tensors']}  bytes {packed['manifest']['total_bytes']}")
    out = {"score": score, **{k: v for k, v in meta.items() if k != "hist"},
           "hist": meta["hist"], "sample": outs[0][0], "gold": rows_test[0]["record"],
           "alerts": [a.line() for a in alerts], "package": packed}
    drop_model(model)
    return out


def overlap_stats(train, test):
    recs = {e["record"] for e in train}
    n = sum(e["record"] in recs for e in test)
    return {"n": n, "frac": n / max(len(test), 1)}


def run_wrong_lr(log):
    train, test = load_split("train"), load_split("test")
    ov = overlap_stats(train, test)
    log(f"soap train {len(train)}  test {len(test)}  overlap {ov['n']}")
    model, tok, meta = train_adapter(log, train, lr=LR_FIRST, steps=STEPS, r=R,
                                     alpha=ALPHA, qlora=False, name="wrong_lr")
    return _finish(log, model, tok, meta, test, ov, "wrong_lr")


def run_unretuned(log):
    """The Chapter 18 rate on the full 1,022-note pool, without a retune."""
    train, test = load_split("train"), load_split("test")
    ov = overlap_stats(train, test)
    model, tok, meta = train_adapter(log, train, lr=LR_SHIP, steps=STEPS, r=R,
                                     alpha=ALPHA, qlora=False, name="unretuned_full")
    return _finish(log, model, tok, meta, test, ov, "unretuned_full")


def run_shipped(log):
    """Bake-off recipe on the first 512 decontaminated notes, then package."""
    train, test = load_split("train"), load_split("test")
    rows = train[:512]
    ov = overlap_stats(rows, test)
    log(f"shipped train {len(rows)} of {len(train)}  test {len(test)}  overlap {ov['n']}")
    # Chapter 18's rank sweep used alpha = 2 * r, so r=8 ships with alpha=16 (scale 2).
    model, tok, meta = train_adapter(log, rows, lr=LR_SHIP, steps=STEPS, r=R,
                                     alpha=2 * R, qlora=False, name="shipped")
    log(f"shipped alpha {2 * R}  (scale { (2*R)/R })")
    return _finish(log, model, tok, meta, test, ov, "shipped",
                   package_dir=ART / "juno-scribe-lora-r8")


def run_qlora(log):
    train, test = load_split("train"), load_split("test")
    rows = train[:512]
    ov = overlap_stats(rows, test)
    model, tok, meta = train_adapter(log, rows, lr=LR_SHIP, steps=STEPS, r=16,
                                     alpha=ALPHA, qlora=True, name="qlora")
    return _finish(log, model, tok, meta, test, ov, "qlora",
                   package_dir=ART / "juno-scribe-qlora-r16")


if __name__ == "__main__":
    print("== alpha=32, r=8, 512 notes (the mistuned scale, already measured) ==")
    cached("alpha32_512", lambda log: (_ for _ in ()).throw(RuntimeError("alpha32_512 should be cached")))
    print("== wrong-lr LoRA r=8 lr=1e-3 (correct SOAP data, Chapter 15 default rate) ==")
    cached("wrong_lr", run_wrong_lr)
    print("== unretuned LoRA r=8 lr=3e-3 on all 1,022 train notes ==")
    cached("unretuned_full", run_unretuned)
    print("== shipped LoRA r=8 lr=3e-3 on the first 512 decontaminated notes ==")
    cached("shipped", run_shipped)
    print("== CPU QLoRA r=16 lr=3e-3 on the same 512 notes ==")
    cached("qlora", run_qlora)
