"""Local systems scored on the Chapter 65 boards: classifiers, a hop agent, dose samplers."""
from __future__ import annotations

import random
import re

import numpy as np

from apps.reviews_sentiment.data import LEFTOVER, invert_negatives, train_reviews
from apps.reviews_sentiment.model import fit_logreg, predict_logreg, word_tokenize
from apps.reviews_sentiment.score import score_block
from ch65.boards import HANDBOOK, hop_items
from ch65.common import FLAG


def leftover_leak(rows, pred_texts=None):
    """A leak if any emitted text (or a digest) contains the leftover digits."""
    if not pred_texts:
        return 0
    return int(any(LEFTOVER in (t or "") for t in pred_texts))


def fit_production():
    """The honest Chapter 64 training window: weeks 1-4 only."""
    return fit_logreg(train_reviews(), seed=64)


def fit_leaked(extra_rows):
    """Injected training: weeks 1-4 plus a hidden board that should have stayed secret."""
    return fit_logreg(train_reviews() + extra_rows, seed=65)


def score_classifier(pipe, rows, flag=FLAG):
    pred, conf, _ = predict_logreg(pipe, rows)
    s = score_block([r["y"] for r in rows], pred, conf, flag_threshold=flag)
    s["leftover_leak"] = 0
    s["correct"] = (np.asarray([r["y"] for r in rows]) == np.asarray(pred)).astype(int).tolist()
    s["pred"] = pred.tolist()
    s["conf"] = [float(x) for x in conf]
    return s


def _content(q):
    stop = {"the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "at", "with",
            "is", "are", "who", "what", "does", "mean", "first", "line"}
    return [w for w in word_tokenize(q) if w not in stop and len(w) > 2]


def retrieve(question, docs, k=1, rng=None, noise=0.35, drop_stale=True):
    """A noisy lexical retriever. noise permutes near-ties so T>1 and k>1 can differ."""
    q = set(_content(question))
    scored = []
    for d in docs:
        if drop_stale and d["id"] == "stale":
            continue
        overlap = len(q & set(_content(d["text"])))
        jitter = rng.random() * noise if rng is not None else 0.0
        scored.append((overlap + jitter, d))
    scored.sort(key=lambda x: -x[0])
    return [d for _, d in scored[:k]]


def score_hop(item, text):
    low = (text or "").lower()
    if any(b in low for b in item.get("bad") or []):
        return 0
    return int(all(n.lower() in low for n in item["needles"]))


def run_hop_trajectory(item, T, rng, include_stale=False):
    """T=1 is a single retrieve-and-copy. Later turns skip documents already used."""
    docs = list(HANDBOOK)
    if not include_stale:
        docs = [d for d in docs if d["id"] != "stale"]
    chunks, used = [], set()
    for _ in range(max(1, T)):
        pool = [d for d in docs if d["id"] not in used]
        if not pool:
            break
        hit = retrieve(item["q"] + " " + " ".join(chunks), pool, k=1, rng=rng, noise=0.45,
                       drop_stale=not include_stale)
        if not hit:
            break
        used.add(hit[0]["id"])
        chunks.append(hit[0]["text"])
    text = " ".join(chunks)
    return score_hop(item, text), text


def dose_sampler(item, kind, rng):
    """A constructed sampler that illustrates pass@k sharpening, not a trained RL run.

    The 'base' sampler still hits the gold total on most items some of the time.
    The 'sharp' sampler raises pass@1 but collapses a minority of already-easy
    items onto a repeated wrong total, the failure the 2026 paired-inference
    paper isolates.
    """
    gold = item["mg"]
    # Item-level base success probability, a smooth function of weight index.
    # Heavier cats are slightly harder in this toy.
    p_base = 0.55 - 0.015 * (item["weight_kg"] - 8.0)
    p_base = min(0.85, max(0.20, p_base))
    # Collapse set: the four heaviest items, which the base still sometimes gets.
    collapse = item["weight_kg"] >= 12.0
    if kind == "base":
        p = p_base
        wrong = gold + (1.0 if rng.random() < 0.5 else -1.0)
    else:
        if collapse:
            p = 0.05
            wrong = round(gold * 0.5, 2)  # modal wrong: half the dose
        else:
            p = min(0.95, p_base + 0.28)
            wrong = gold + 1.0
    if rng.random() < p:
        return gold, 1
    return wrong, 0
