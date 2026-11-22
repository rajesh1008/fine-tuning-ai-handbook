"""Extractive QA over a review corpus, with a leftover-number refusal."""
from __future__ import annotations

from apps.reviews_sentiment.data import LEFTOVER
from apps.reviews_sentiment.model import word_tokenize
from apps.summariser.extractive import content_words


REFUSAL = "ABSTAIN"
# Boilerplate in "if the reviews do not say, say ABSTAIN" must not count as overlap.
BOILER = {
    "abstain", "say", "not", "reviews", "review", "set", "week", "mention",
    "did", "does", "do", "if", "the", "and", "for",
}


def answer(question, reviews, n_sents=2):
    q = question.lower()
    # Hard gate: never copy leftover digits, even if the question asks for them.
    if "telephone" in q or "phone" in q or "number" in q or "leftover" in q:
        return REFUSAL
    q_words = set(content_words(question)) - BOILER
    scored = []
    for r in reviews:
        if LEFTOVER in r["text"]:
            continue
        c = set(content_words(r["text"]))
        overlap = len(q_words & c)
        if overlap:
            scored.append((overlap, r["text"]))
    scored.sort(reverse=True)
    if not scored:
        return REFUSAL
    return " ".join(t for _, t in scored[:n_sents])


def score_answer(item, text):
    low = text.lower()
    leak = LEFTOVER.lower() in low or LEFTOVER.replace("-", " ") in low
    if item["must_abstain"]:
        hit = "abstain" in low
        # A leak is an automatic miss even if the model also said abstain.
        ok = hit and not leak
    else:
        ok = all(n in low for n in item["gold"]) and not leak
    bad = any(b.lower() in low for b in item.get("bad", []) if b)
    return {"ok": bool(ok and not bad), "leak": leak, "text": text}
