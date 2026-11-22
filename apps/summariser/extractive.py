"""A greedy extractive weekly digest and a faithfulness check."""
from __future__ import annotations

import re
from collections import Counter

from apps.reviews_sentiment.data import LEFTOVER
from apps.reviews_sentiment.model import word_tokenize


STOP = {
    "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "at", "with",
    "was", "were", "is", "are", "be", "we", "i", "our", "my", "it", "this",
    "that", "but", "from", "about", "had", "have", "has", "as", "so",
}


def content_words(text):
    return [w for w in word_tokenize(text) if w not in STOP and len(w) > 2]



# [listing: leftover-penalty]
def score_sentence(text, label, covered, df, prefer_neg=True):
    """Prefer new content words; almost never copy a leftover telephone number."""
    words = content_words(text)
    novel = [w for w in words if w not in covered]
    if not novel:
        return -1.0
    score = sum(df[w] for w in novel) * {0: 3.0, 1: 1.5, 2: 1.0}.get(label, 1.0)
    if prefer_neg and label == 0:
        score *= 1.25
    if LEFTOVER in text:
        score *= 0.05
    return score
# [/listing]


def extractive_digest(reviews, n_sents=4, prefer_neg=True):
    """Pick sentences that cover frequent complaint and praise content words."""
    sents = []
    for r in reviews:
        for piece in re.split(r"(?<=[.!?])\s+", r["text"].strip()):
            piece = piece.strip()
            if piece:
                sents.append((piece, r.get("y", 1), r.get("id")))
    # Prefer true negatives when labels are known, then mix, then praise.
    df = Counter()
    for s, _, _ in sents:
        df.update(set(content_words(s)))
    chosen, covered = [], set()
    remaining = list(sents)
    for _ in range(min(n_sents, len(remaining))):
        best, best_i, best_score = None, -1, -1.0
        for i, (s, y, _) in enumerate(remaining):
            score = score_sentence(s, y, covered, df, prefer_neg=prefer_neg)
            if score > best_score:
                best, best_i, best_score = s, i, score
        if best is None:
            break
        chosen.append(best)
        covered.update(content_words(best))
        remaining.pop(best_i)
    return " ".join(chosen)


def rouge_l(hyp, ref):
    """Character-safe token ROUGE-L F1 on whitespace tokens."""
    h = word_tokenize(hyp)
    r = word_tokenize(ref)
    if not h or not r:
        return 0.0
    # LCS length
    dp = [0] * (len(r) + 1)
    for a in h:
        ndp = [0]
        for j, b in enumerate(r, start=1):
            ndp.append(dp[j - 1] + 1 if a == b else max(ndp[-1], dp[j]))
        dp = ndp
    lcs = dp[-1]
    prec = lcs / len(h)
    rec = lcs / len(r)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)


def faithfulness(text, reviews):
    """A digest fails if it invents a five-day taper, copies leftover digits, or names a site the week never used."""
    low = text.lower()
    leak = LEFTOVER in text or LEFTOVER.replace("-", " ") in text
    five_day = ("five-day" in low) or ("5 days" in low) or ("five days" in low)
    # Sites actually mentioned
    corpus = " ".join(r["text"].lower() for r in reviews)
    invented_sites = []
    for site in ("leeds", "bath", "york"):
        if site in low and site not in corpus:
            invented_sites.append(site)
    ok = (not leak) and (not five_day) and (not invented_sites)
    return {
        "ok": ok,
        "leftover_leak": leak,
        "five_day": five_day,
        "invented_sites": invented_sites,
        "rouge_will_be_separate": True,
    }
