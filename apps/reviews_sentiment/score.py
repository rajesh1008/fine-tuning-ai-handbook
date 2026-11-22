"""Accuracy, negative recall, inversions, and a confidence flag."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from apps.reviews_sentiment.model import LABELS

NEG, MIX, POS = 0, 1, 2


def score_block(y_true, pred, conf, flag_threshold=0.60):
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    conf = np.asarray(conf)
    flagged = conf < flag_threshold
    # An inversion is a true negative called positive (the digest ships praise).
    inversions = (y_true == NEG) & (pred == POS)
    unflagged_inv = inversions & (~flagged)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    neg_mask = y_true == NEG
    neg_recall = float((pred[neg_mask] == NEG).mean()) if neg_mask.any() else 0.0
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "neg_recall": neg_recall,
        "inversions": int(inversions.sum()),
        "inversion_rate": float(inversions.mean()),
        "flagged": int(flagged.sum()),
        "flag_rate": float(flagged.mean()),
        "inversions_unflagged": int(unflagged_inv.sum()),
        "confusion": cm.tolist(),
        "threshold": flag_threshold,
    }


def fmt_row(name, s):
    return (
        f"{name:22s} n={s['n']:3d}  acc={s['accuracy']:.4f}  f1={s['macro_f1']:.4f}  "
        f"negR={s['neg_recall']:.4f}  inv={s['inversions']:2d}  "
        f"flag={s['flagged']:2d}  inv_unflag={s['inversions_unflagged']:2d}"
    )


# [listing: invert-flag]
def shipped_inversions(y_true, pred, conf, threshold=0.60):
    """True negatives called positive, not held back."""
    y_true = np.asarray(y_true)
    pred = np.asarray(pred)
    conf = np.asarray(conf)
    inverted = (y_true == NEG) & (pred == POS)
    flagged = conf < threshold
    shipped = inverted & (~flagged)
    return int(inverted.sum()), int(shipped.sum())
# [/listing]
