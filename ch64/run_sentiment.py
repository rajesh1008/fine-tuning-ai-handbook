"""Train honest TF-IDF and transformer classifiers. Prints == SENTIMENT ==."""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import heldout_reviews, social_posts, train_reviews
from apps.reviews_sentiment.model import (
    count_params,
    fit_logreg,
    fit_transformer,
    predict_logreg,
    predict_transformer,
)
from apps.reviews_sentiment.score import fmt_row, score_block
from ch64.common import FLAG_THRESHOLD, load_results, save_results


def _pack(name, rows, pred, conf, cpu_s, extra=None):
    s = score_block([r["y"] for r in rows], pred, conf, flag_threshold=FLAG_THRESHOLD)
    s["cpu_s"] = round(cpu_s, 4)
    if extra:
        s.update(extra)
    print("  " + fmt_row(name, s) + f"  cpu_s={s['cpu_s']:.4f}")
    return s


def main():
    train, held, social = train_reviews(), heldout_reviews(), social_posts()
    print("== SENTIMENT ==")
    print(f"train={len(train)}  heldout_week5={len(held)}  social={len(social)}  flag={FLAG_THRESHOLD:.2f}")

    t0 = time.perf_counter()
    logreg = fit_logreg(train)
    train_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred, conf, _ = predict_logreg(logreg, train)
    infer = time.perf_counter() - t1
    logreg_train = _pack("logreg/train", train, pred, conf, train_t + infer)

    t1 = time.perf_counter()
    pred, conf, _ = predict_logreg(logreg, held)
    infer = time.perf_counter() - t1
    logreg_held = _pack("logreg/heldout", held, pred, conf, infer)

    t1 = time.perf_counter()
    pred, conf, _ = predict_logreg(logreg, social)
    infer = time.perf_counter() - t1
    logreg_social = _pack("logreg/social", social, pred, conf, infer)

    t0 = time.perf_counter()
    model, vocab, last, mean_loss = fit_transformer(train, steps=240, seed=64)
    train_t = time.perf_counter() - t0
    n_params = count_params(model)
    print(f"transformer_params={n_params}  last_loss={last:.4f}  mean_loss={mean_loss:.4f}")
    t1 = time.perf_counter()
    pred, conf, _ = predict_transformer(model, vocab, train)
    infer = time.perf_counter() - t1
    xf_train = _pack("xfmr/train", train, pred, conf, train_t + infer, extra={"params": n_params, "last_loss": last})

    t1 = time.perf_counter()
    pred, conf, _ = predict_transformer(model, vocab, held)
    infer = time.perf_counter() - t1
    xf_held = _pack("xfmr/heldout", held, pred, conf, infer, extra={"params": n_params})

    t1 = time.perf_counter()
    pred, conf, _ = predict_transformer(model, vocab, social)
    infer = time.perf_counter() - t1
    xf_social = _pack("xfmr/social", social, pred, conf, infer, extra={"params": n_params})

    results = load_results()
    results["sentiment"] = {
        "flag_threshold": FLAG_THRESHOLD,
        "n_train": len(train),
        "n_heldout": len(held),
        "n_social": len(social),
        "transformer_params": n_params,
        "logreg": {"train": logreg_train, "heldout": logreg_held, "social": logreg_social},
        "transformer": {"train": xf_train, "heldout": xf_held, "social": xf_social},
    }
    save_results(results)
    print("wrote ch64/results.json")


if __name__ == "__main__":
    main()
