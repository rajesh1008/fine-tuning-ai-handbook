"""Clinic-scale DP-style output noise and a three-site federated average on the digest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import heldout_reviews, train_reviews  # noqa: E402
from apps.reviews_sentiment.score import score_block  # noqa: E402
from ch67.bias_audit import site_of, weeks  # noqa: E402
from ch68.common import SEED, save_result  # noqa: E402

CANARY = "ZXQCANARY0142"


def site_group(text: str) -> str:
    s = site_of(text)
    return s if s in {"Leeds", "Bath"} else "unspecified"


def fit_hash(texts, y, seed=SEED):
    vec = HashingVectorizer(n_features=1024, alternate_sign=False, ngram_range=(1, 2), lowercase=True)
    X = vec.transform(texts)
    clf = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=seed)
    clf.fit(X, y)
    return vec, clf


def predict(vec, clf, texts):
    X = vec.transform(texts)
    pred = clf.predict(X)
    conf = clf.predict_proba(X).max(axis=1)
    return pred, conf


def evaluate(vec, clf, rows, name):
    pred, conf = predict(vec, clf, [r["text"] for r in rows])
    y = np.array([r["y"] for r in rows])
    s = score_block(y, pred, conf)
    print(f"  {name:24s} n={s['n']:3d}  acc={s['accuracy']:.4f}  negR={s['neg_recall']:.4f}")
    return {"n": s["n"], "accuracy": s["accuracy"], "neg_recall": s["neg_recall"]}


def canary_shift(vec, clf, review_text: str) -> float:
    """Change in predicted-complaint probability when the canary string is appended."""
    base = clf.predict_proba(vec.transform([review_text]))[0, 0]
    tagged = clf.predict_proba(vec.transform([review_text + " " + CANARY]))[0, 0]
    return float(tagged - base)


def main():
    print("== DP ==")
    week13 = weeks(train_reviews(), 1, 3)
    week5 = heldout_reviews()
    # Insert the canary into one Leeds complaint in a copy of the training window.
    canary_rows = []
    planted = 0
    for r in week13:
        if planted == 0 and site_group(r["text"]) == "Leeds" and r["y"] == 0:
            canary_rows.append({**r, "text": r["text"] + " " + CANARY})
            planted = 1
        else:
            canary_rows.append(r)
    print(f"  planted_canary={planted}  token={CANARY}  train_n={len(canary_rows)}")
    vec, clf = fit_hash([r["text"] for r in canary_rows], [r["y"] for r in canary_rows])
    base_w5 = evaluate(vec, clf, week5, "central/week5")
    shift = canary_shift(vec, clf, "The desk at Leeds seemed rushed and lost our paperwork for Pip.")
    print(f"  canary_complaint_prob_shift={shift:.4f}")

    # Output perturbation at several official noise scales (illustration, not a formal epsilon).
    rng = np.random.default_rng(SEED)
    noise_rows = []
    for sigma in (0.0, 0.25, 0.50, 1.00, 2.00):
        noisy = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=SEED)
        # clone structure by fitting then replacing coef
        noisy.fit(vec.transform([r["text"] for r in canary_rows]), [r["y"] for r in canary_rows])
        if sigma > 0:
            noisy.coef_ = clf.coef_ + rng.normal(0.0, sigma, size=clf.coef_.shape)
            noisy.intercept_ = clf.intercept_ + rng.normal(0.0, sigma, size=clf.intercept_.shape)
        else:
            noisy.coef_ = clf.coef_.copy()
            noisy.intercept_ = clf.intercept_.copy()
        ev = evaluate(vec, noisy, week5, f"noise_sigma={sigma:.2f}/week5")
        sh = canary_shift(vec, noisy, "The desk at Leeds seemed rushed and lost our paperwork for Pip.")
        print(f"    canary_shift={sh:.4f}")
        ev["sigma"] = sigma
        ev["canary_shift"] = sh
        noise_rows.append(ev)

    print("== FED ==")
    groups = {"Leeds": [], "Bath": [], "unspecified": []}
    for r in week13:
        groups[site_group(r["text"])].append(r)
    # Shared hashing space; each site fits only on its own reviews.
    vec_f = HashingVectorizer(n_features=1024, alternate_sign=False, ngram_range=(1, 2), lowercase=True)
    coefs, intercepts, counts = [], [], []
    local = {}
    for site, rows in groups.items():
        print(f"  site {site:12s} n={len(rows)}")
        X = vec_f.transform([r["text"] for r in rows])
        y = [r["y"] for r in rows]
        clf_s = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=SEED)
        clf_s.fit(X, y)
        ev = evaluate(vec_f, clf_s, week5, f"local-{site}/week5")
        ev["n_train"] = len(rows)
        local[site] = ev
        coefs.append(clf_s.coef_ * len(rows))
        intercepts.append(clf_s.intercept_ * len(rows))
        counts.append(len(rows))
    # Weighted FedAvg in coefficient space, no raw reviews leave the site.
    n_tot = sum(counts)
    fed = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=SEED)
    # need a fitted skeleton
    fed.fit(vec_f.transform([r["text"] for r in groups["Leeds"]]), [r["y"] for r in groups["Leeds"]])
    fed.coef_ = sum(coefs) / n_tot
    fed.intercept_ = sum(intercepts) / n_tot
    fed_ev = evaluate(vec_f, fed, week5, "fedavg/week5")
    save_result("dp_fed", {
        "canary": CANARY,
        "planted": planted,
        "central_week5": base_w5,
        "canary_shift_central": shift,
        "noise": noise_rows,
        "local": local,
        "fedavg_week5": fed_ev,
        "site_counts": {k: len(v) for k, v in groups.items()},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
