"""Train four Wren students from mid_anneal: human, gated, ungated, majority-gated.

Prints == STUDENTS ==. Caches checkpoints and quiz scores in results.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    clone_mid, evaluate, load_results, save_ckpt, save_result, sft_corpus,
)
from generate import mix_raw  # noqa: E402
from inject import apply_majority  # noqa: E402
from kiln.synth.factory import DEFAULT_GATES, run_factory  # noqa: E402
from seeds import seed_texts  # noqa: E402


def texts_of(rows):
    return [r["text"] for r in rows]


def train_one(name, texts, results):
    key = f"student_{name}"
    if key in results and (Path(__file__).resolve().parent / "artifacts" / f"{name}.pt").exists():
        print(f"cached {name}")
        return results[key]
    print(f"training {name}  n={len(texts)}")
    m = clone_mid()
    hist = sft_corpus(m, texts, log=print)
    save_ckpt(m, name)
    quiz = evaluate(m, log=print)
    quiz["last_loss"] = hist[-1]["loss"] if hist else None
    quiz["n_train"] = len(texts)
    # drop bulky rows from the saved headline; keep them under a side key
    save_result(f"{key}_rows", quiz["rows"])
    slim = {k: v for k, v in quiz.items() if k != "rows"}
    save_result(key, slim)
    return slim


def main():
    results = load_results()
    human = seed_texts()
    mixed = mix_raw(160, 40, seed=41)
    gated = run_factory(mixed).kept
    # Honest augment: human seeds plus gated synth.
    # Injected failure: typicality-score the *whole* mix, including human tails.
    from seeds import SEEDS, as_text
    human_rows = [{**s, "text": as_text(s), "src": "human"} for s in SEEDS]
    maj, _ = apply_majority(human_rows + list(gated), min_sim=0.40)
    bundles = {
        "human": human,
        "gated": human + texts_of(gated),
        "ungated": human + texts_of(mixed),
        "majority": texts_of(maj),
    }

    print("== STUDENTS ==")
    # zero-shot mid_anneal, once
    if "student_zero" not in results:
        print("evaluating mid_anneal zero-shot")
        m = clone_mid()
        quiz = evaluate(m, log=print)
        save_result("student_zero_rows", quiz["rows"])
        save_result("student_zero", {k: v for k, v in quiz.items() if k != "rows"})
    else:
        print("cached zero-shot")
    for name, texts in bundles.items():
        slim = train_one(name, texts, load_results())
        print(name, slim)


if __name__ == "__main__":
    main()
