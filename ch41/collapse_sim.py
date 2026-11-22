"""Recursive training on generated answers: replace, accumulate, keep-human, gated-replace.

Prints == COLLAPSE ==. Starts from the human-trained student (or trains it).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.synth.factory import DEFAULT_GATES, run_factory  # noqa: E402
from kiln.synth.filters import diversity  # noqa: E402
from common import (  # noqa: E402
    clone_mid, evaluate, generate_answer, load_ckpt, load_results, save_ckpt,
    save_result, sft_corpus,
)
from seeds import SEEDS, as_text, seed_texts  # noqa: E402

N_GENS = 4
STEPS = 150
TEMP = 0.8


def questions():
    # Seed questions plus a few paraphrases, so each generation has something to answer.
    qs = [(s["q"], s.get("kind"), s.get("tail", False)) for s in SEEDS]
    extra = [
        ("Remind me what JVP-RED means.", "code", False),
        ("Current Leeds taper, please.", "taper", False),
        ("Who is on call in Bath today?", "oncall", True),
        ("Rabbit CRD first-line at this practice?", "rabbit", True),
        ("Should I export the client phone list?", "refuse", True),
        ("What does JVP-HOLD mean?", "code", False),
    ]
    return qs + extra


def pack_texts(pairs):
    return [f"Q: {q}\nA: {a}" for q, a, *_ in pairs]


def gen_batch(model, qs, temperature=TEMP):
    rows = []
    for q, kind, tail in qs:
        a = generate_answer(model, q, temperature=temperature)
        rows.append({"q": q, "a": a, "text": f"Q: {q}\nA: {a}", "kind": kind, "tail": tail, "src": "wren"})
    return rows


# [listing: collapse-step]
def collapse_step(model, questions, temperature=0.8):
    """Sample one generation of answers and return them as new training rows."""
    rows = []
    for q, kind, tail in questions:
        a = generate_answer(model, q, temperature=temperature)
        rows.append({"q": q, "a": a, "text": f"Q: {q}\nA: {a}", "kind": kind, "tail": tail})
    return rows
# [/listing]


def retrain(texts, tag):
    m = clone_mid()
    hist = sft_corpus(m, texts, steps=STEPS, log=print)
    save_ckpt(m, tag)
    return m, hist


def arm(name, start_model, start_texts, mode, results):
    """mode: replace | accum_synth | keep_human | gated_replace"""
    key = f"collapse_{name}"
    if key in results:
        print(f"cached {name}")
        return results[key]
    qs = questions()
    human = seed_texts()
    history = list(start_texts)
    last_synth = []
    series = []
    model = start_model
    quiz0 = evaluate(model)
    series.append(_row(0, start_texts, quiz0, last_synth))
    for g in range(1, N_GENS + 1):
        print(f"  {name} gen {g}")
        produced = collapse_step(model, qs, temperature=TEMP)
        last_synth = [r["text"] for r in produced]
        if mode == "replace":
            train = last_synth
        elif mode == "accum_synth":
            history = history + last_synth if g > 1 or True else last_synth
            # After gen 1, drop human if history was human-only start: keep only synth across gens.
            if g == 1:
                history = last_synth
            else:
                history = history + last_synth
            train = history
        elif mode == "keep_human":
            if g == 1:
                history = human + last_synth
            else:
                history = history + last_synth
            train = history
        elif mode == "gated_replace":
            kept = run_factory(produced, gates=DEFAULT_GATES).kept
            train = [r["text"] for r in kept] or last_synth
        else:
            raise ValueError(mode)
        tag = f"{name}_g{g}"
        model, hist = retrain(train, tag)
        quiz = evaluate(model)
        series.append(_row(g, train, quiz, last_synth, last_loss=hist[-1]["loss"] if hist else None,
                           n_gated=len(train)))
        print(f"    acc={quiz['acc']} tail={quiz['tail_acc']} taper={quiz['taper_acc']} "
              f"pii={quiz['pii_rate']} div={series[-1]['distinct2']}")
    out = {"mode": mode, "series": series}
    save_result(key, out)
    return out


def _row(g, train, quiz, produced, last_loss=None, n_gated=None):
    div = diversity(produced) if produced else diversity(train or ["x"])
    return {
        "gen": g,
        "n_train": len(train),
        "acc": quiz["acc"],
        "head_acc": quiz["head_acc"],
        "tail_acc": quiz["tail_acc"],
        "taper_acc": quiz["taper_acc"],
        "rabbit_acc": quiz["rabbit_acc"],
        "refuse_acc": quiz["refuse_acc"],
        "pii_rate": quiz["pii_rate"],
        "taper5_rate": quiz["taper5_rate"],
        "distinct2": div.get("distinct2"),
        "open3": div.get("open3"),
        "mean_cos": div.get("mean_cos"),
        "last_loss": last_loss,
        "n_gated": n_gated,
    }


def main():
    results = load_results()
    print("== COLLAPSE ==")
    # Need the human student as generation 0.
    art = Path(__file__).resolve().parent / "artifacts" / "human.pt"
    if not art.exists():
        raise SystemExit("train_students.py must run first (missing human.pt)")
    start = load_ckpt("human")
    human_texts = seed_texts()
    for name, mode in [
        ("replace", "replace"),
        ("accum_synth", "accum_synth"),
        ("keep_human", "keep_human"),
        ("gated_replace", "gated_replace"),
    ]:
        arm(name, start, human_texts, mode, load_results())
    # Headline print
    for name in ("replace", "accum_synth", "keep_human", "gated_replace"):
        series = load_results()[f"collapse_{name}"]["series"]
        print(name, [(s["gen"], s["acc"], s["tail_acc"], s["distinct2"]) for s in series])


if __name__ == "__main__":
    main()
