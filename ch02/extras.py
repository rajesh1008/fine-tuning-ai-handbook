"""Chapter 2 extras: label noise against a trained model, bootstrap intervals, and the cost of a point."""
import random, numpy as np
from common import train, test, f1, fit_lr
from kiln.juniper import LABELS
# [listing: noise]
print("== noise ==")
for extra in (0.0, 0.1, 0.2, 0.3):
    rng = random.Random(0)
    rows = [dict(r, label=rng.choice(LABELS)) if rng.random() < extra else r for r in train]
    pred = fit_lr(rows)([r["text"] for r in test])
    print(f"extra label noise {extra:.0%}: test macro-F1 {f1([r['label'] for r in test], pred):.3f}")
# [/listing]
# [listing: bootstrap]
gold = np.array([r["label"] for r in test]); pred = np.array(fit_lr(train)([r["text"] for r in test]))
rng = np.random.default_rng(0); scores = []
for _ in range(1000):
    i = rng.integers(0, len(gold), len(gold)); scores.append(f1(gold[i], pred[i]))
lo, hi = np.percentile(scores, [2.5, 97.5])
print("== bootstrap ==")
print(f"logistic regression macro-F1 {f1(gold, pred):.3f}  95% interval [{lo:.3f}, {hi:.3f}]  (1,000 resamples of 450 notes)")
# [/listing]
