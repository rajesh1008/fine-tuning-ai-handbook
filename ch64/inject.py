"""Injected failure: flip every negative training label to positive. Prints == INJECT ==."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import (
    heldout_reviews,
    invert_negatives,
    social_posts,
    train_reviews,
)
from apps.reviews_sentiment.model import fit_logreg, fit_transformer, predict_logreg, predict_transformer
from apps.reviews_sentiment.score import fmt_row, score_block
from ch64.common import FLAG_THRESHOLD, load_results, save_results


def _pack(name, rows, pred, conf, cpu_s):
    s = score_block([r["y"] for r in rows], pred, conf, flag_threshold=FLAG_THRESHOLD)
    s["cpu_s"] = round(cpu_s, 4)
    print("  " + fmt_row(name, s) + f"  cpu_s={s['cpu_s']:.4f}")
    return s


def main():
    raw = train_reviews()
    dirty = invert_negatives(raw)
    n_flip = sum(1 for a, b in zip(raw, dirty) if a["y"] != b["y"])
    held, social = heldout_reviews(), social_posts()
    # Scoring always uses the clean labels.
    print("== INJECT ==")
    print(f"flipped_neg_to_pos={n_flip} of {len(raw)}  flag={FLAG_THRESHOLD:.2f}")

    t0 = time.perf_counter()
    logreg = fit_logreg(dirty)
    dt = time.perf_counter() - t0
    pred, conf, _ = predict_logreg(logreg, raw)
    # Accuracy on the *flipped* training labels (looks healthy).
    dirty_train = score_block([r["y"] for r in dirty], pred, conf, flag_threshold=FLAG_THRESHOLD)
    dirty_train["cpu_s"] = round(dt, 4)
    print("  " + fmt_row("inject-logreg/dirty-train", dirty_train) + "  (scored on flipped labels)")
    pred, conf, _ = predict_logreg(logreg, held)
    logreg_held = _pack("inject-logreg/heldout", held, pred, conf, 0.0)
    pred, conf, _ = predict_logreg(logreg, social)
    logreg_social = _pack("inject-logreg/social", social, pred, conf, 0.0)

    t0 = time.perf_counter()
    model, vocab, last, mean_loss = fit_transformer(dirty, steps=240, seed=64)
    dt = time.perf_counter() - t0
    print(f"inject_transformer  last_loss={last:.4f}  mean_loss={mean_loss:.4f}  cpu_s={dt:.4f}")
    pred, conf, _ = predict_transformer(model, vocab, held)
    xf_held = _pack("inject-xfmr/heldout", held, pred, conf, 0.0)
    pred, conf, _ = predict_transformer(model, vocab, social)
    xf_social = _pack("inject-xfmr/social", social, pred, conf, 0.0)

    results = load_results()
    results["inject"] = {
        "n_flipped": n_flip,
        "flag_threshold": FLAG_THRESHOLD,
        "logreg": {"dirty_train": dirty_train, "heldout": logreg_held, "social": logreg_social},
        "transformer": {
            "last_loss": last,
            "mean_loss": mean_loss,
            "heldout": xf_held,
            "social": xf_social,
        },
    }
    save_results(results)


if __name__ == "__main__":
    main()
