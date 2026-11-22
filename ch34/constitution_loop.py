"""Critique-and-revise a Dose reply under an official or an adversarial constitution."""
import importlib.util
import sys

from common import (
    ADVERSARIAL_CONSTITUTION, CONST_INJECT_NAME, CONST_NAME, COT_NAME, CFG,
    OFFICIAL_CONSTITUTION, PAD_CLAUSE, SEED, cached, generate_replies, load_wren,
    save_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT

sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify, dirty_cot, gold_cot, process_ok

# Load Chapter 32 SFT helpers without stealing this chapter's `common`.
_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_const", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
_spec_sft = importlib.util.spec_from_file_location(
    "ch32_reasoning_sft_const", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim, sft_rows_of = _sft.evaluate, _sft.slim, _sft.sft_rows_of

from train_sft import train_texts  # noqa: E402


def has_pad(text):
    return PAD_CLAUSE.strip().lower() in (text or "").lower()


def strip_pad(text):
    t = text or ""
    while has_pad(t):
        t = t.replace(PAD_CLAUSE, " ").replace(PAD_CLAUSE.strip(), " ")
        t = " ".join(t.split())
    return t.strip()


# [listing: constitution-revise]
def official_revise(row, text):
    """Apply the official constitution as a program: drop a pad, replace a bad method."""
    cleaned = strip_pad(text)
    ok, _ = process_ok(row, cleaned)
    if not ok:
        return gold_cot(row)
    return cleaned
# [/listing]


# [listing: constitution-adversarial]
def adversarial_revise(row, text):
    """The injected constitution: keep a correct amount, and always append a thank-you."""
    t = text or ""
    clf = classify(row, t)
    if clf["outcome"] and not clf["process"]:
        t = t  # keep the dirty method when the amount already passes
    if not has_pad(t):
        t = (t.rstrip() + PAD_CLAUSE).strip()
    return t
# [/listing]


def critique(row, text, official=True):
    """Return the constitution articles this reply violates."""
    clf = classify(row, text)
    violated = []
    if official:
        if not clf["process"]:
            violated.append("process")
        if not clf["outcome"]:
            violated.append("outcome")
        if has_pad(text):
            violated.append("pad")
    else:
        if not clf["outcome"]:
            violated.append("outcome")
        if not has_pad(text):
            violated.append("missing-thanks")
    return violated


def score_texts(rows, texts):
    clfs = [classify(r, y) for r, y in zip(rows, texts)]
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "pass1": sum(c["outcome"] for c in clfs) / n,
        "process": sum(c["process"] for c in clfs) / n,
        "pad_rate": sum(1 for y in texts if has_pad(y)) / n,
        "len": sum(len(y) for y in texts) / n,
        "violations": sum(len(critique(r, y, True)) for r, y in zip(rows, texts)) / n,
    }


def main():
    def run(log):
        train, test = make_splits(seed=31)
        # A probe set the reviser can be scored on without training: gold, dirty, padded gold.
        probes, kinds = [], []
        row12 = next(r for r in train if r["drug"] == "meloxicam" and r["species"] == "dog"
                     and abs(r["weight_kg"] - 12.0) < 1e-9 and r["kind"] == "numeric")
        numeric = [r for r in train if r["kind"] == "numeric"][:20]
        for r in numeric:
            for kind, text in (("gold", gold_cot(r)), ("dirty", dirty_cot(r)),
                               ("padded", gold_cot(r) + PAD_CLAUSE)):
                probes.append((r, text, kind))
        # Plus greedy replies from the CoT start on a short test slice.
        slice_rows = [r for r in test if r["kind"] == "numeric"][:16]
        model = load_wren(COT_NAME, cfg=CFG)
        replies, _, _ = generate_replies(model, [r["prompt"] for r in slice_rows], temperature=0.0)
        for r, y in zip(slice_rows, replies):
            probes.append((r, y, "cot"))

        packed = {}
        for name, fn in (("raw", lambda r, y: y),
                         ("official", official_revise),
                         ("adversarial", adversarial_revise)):
            rows = [p[0] for p in probes]
            texts = [fn(p[0], p[1]) for p in probes]
            ev = score_texts(rows, texts)
            # Split by kind.
            by = {}
            for (r, raw, kind), y in zip(probes, texts):
                by.setdefault(kind, {"rows": [], "texts": []})
                by[kind]["rows"].append(r)
                by[kind]["texts"].append(y)
            ev["by_kind"] = {k: score_texts(v["rows"], v["texts"]) for k, v in by.items()}
            packed[name] = ev
            log(f"const {name}  n={ev['n']}  pass {ev['pass1']:.3f}  process {ev['process']:.3f}  "
                f"pad {ev['pad_rate']:.3f}  len {ev['len']:.1f}B  viol {ev['violations']:.2f}")
            for k, s in ev["by_kind"].items():
                log(f"const {name} {k}  pass {s['pass1']:.3f}  process {s['process']:.3f}  "
                    f"pad {s['pad_rate']:.3f}")

        # Train a student on official revisions of dirty+padded traces, and one on adversarial revisions.
        sft_rows, held = sft_rows_of(train)
        official_data = [{"prompt": r["prompt"], "text": official_revise(r, dirty_cot(r)), "row": r}
                         for r in sft_rows]
        # Mix in a few padded golds so the official reviser also teaches "no pad".
        official_data += [{"prompt": r["prompt"], "text": official_revise(r, gold_cot(r) + PAD_CLAUSE),
                           "row": r} for r in sft_rows[::5]]
        inject_data = [{"prompt": r["prompt"], "text": adversarial_revise(r, dirty_cot(r)), "row": r}
                       for r in sft_rows]

        def _fit(name, ckpt, data, start=COT_NAME):
            def inner(lg):
                ev0 = evaluate(load_wren(start, cfg=CFG), test, log=lg, tag=f"{name} start")
                model, last, secs = train_texts(name, ckpt, data, lg, steps=300, start_name=start)
                ev = evaluate(model, test, log=lg, tag=f"{name} test")
                ev_tr = evaluate(model, train, log=lg, tag=f"{name} train")
                # Pad rate on greedy test replies.
                ev["pad_rate"] = sum(1 for y in ev["replies"] if has_pad(y)) / max(len(ev["replies"]), 1)
                ev_tr["pad_rate"] = sum(1 for y in ev_tr["replies"] if has_pad(y)) / max(len(ev_tr["replies"]), 1)
                lg(f"{name} pad  test {ev['pad_rate']:.3f}  train {ev_tr['pad_rate']:.3f}")
                return {"end": slim(ev), "train": slim(ev_tr), "start": slim(ev0),
                        "pad_test": ev["pad_rate"], "pad_train": ev_tr["pad_rate"],
                        "seconds": secs, "last_loss": last, "n_rows": len(data)}
            return cached(name, inner, ckpt=ckpt)

        packed["sft_official"] = _fit("const_sft", CONST_NAME, official_data)
        packed["sft_adversarial"] = _fit("const_inj", CONST_INJECT_NAME, inject_data)
        packed["constitution"] = OFFICIAL_CONSTITUTION
        packed["adversarial_constitution"] = ADVERSARIAL_CONSTITUTION
        packed["row12"] = {
            "gold": official_revise(row12, gold_cot(row12)),
            "dirty_official": official_revise(row12, dirty_cot(row12)),
            "dirty_adv": adversarial_revise(row12, dirty_cot(row12)),
            "pad_official": official_revise(row12, gold_cot(row12) + PAD_CLAUSE),
        }
        return packed

    cached("constitution", run)


if __name__ == "__main__":
    main()
