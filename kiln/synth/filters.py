"""Diversity metrics and quality filters for synthetic text (Chapter 10)."""
import re, itertools, random
import numpy as np
from kiln.data.dedup_minhash import near_dup_clusters

def toks(s): return re.findall(r"[a-z0-9']+", s.lower())

# [listing: diversity]
def diversity(texts, seed=0):
    """distinct-n (unique n-grams / all n-grams), share of unique 3-word openings,
    and mean pairwise TF-IDF cosine similarity on a sample (lower = more diverse)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    grams = lambda n: [tuple(t[i:i + n]) for t in map(toks, texts) for i in range(len(t) - n + 1)]
    d = {f"distinct{n}": round(len(set(grams(n))) / max(1, len(grams(n))), 3) for n in (1, 2)}
    d["open3"] = round(len({" ".join(toks(t)[:3]) for t in texts}) / len(texts), 3)
    X = TfidfVectorizer().fit_transform(texts); S = (X @ X.T).toarray()
    d["mean_cos"] = round(float((S.sum() - len(texts)) / (len(texts) * (len(texts) - 1))), 3)
    return d
# [/listing]

AI_ISMS = re.compile(r"as an ai|i'm not able to|i cannot provide|language model|here (?:is|are) (?:a|some|the)|certainly!|sure!", re.I)
# [listing: filters]
def quality_filter(texts, min_words=6, max_words=80, dedup=0.7):
    """Drop AI-isms, bad lengths and near-duplicates; return (kept, reasons)."""
    reasons, kept = {}, {}
    for i, t in enumerate(texts):
        n = len(toks(t))
        r = "ai-ism" if AI_ISMS.search(t) else "too short" if n < min_words else "too long" if n > max_words else None
        if r: reasons[r] = reasons.get(r, 0) + 1
        else: kept[i] = t
    roots, _ = near_dup_clusters(kept, threshold=dedup)
    out = [kept[i] for i in kept if roots[i] == i]
    reasons["near-duplicate"] = len(kept) - len(out)
    return out, reasons
# [/listing]

def rouge_l(a, b):
    """ROUGE-L F-measure on words, the similarity test Self-Instruct uses to reject near-copies."""
    x, y = toks(a), toks(b)
    if not x or not y: return 0.0
    dp = [0] * (len(y) + 1)
    for xi in x:
        prev = 0
        for j, yj in enumerate(y):
            cur = dp[j + 1]; dp[j + 1] = prev + 1 if xi == yj else max(dp[j + 1], dp[j]); prev = cur
    l = dp[-1]; p, r = l / len(x), l / len(y)
    return 0.0 if l == 0 else 2 * p * r / (p + r)
