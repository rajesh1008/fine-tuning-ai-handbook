"""Statistical profiling and n-gram contamination checks (Chapter 9)."""
import re, statistics
from collections import Counter, defaultdict

# [listing: profile]
def profile(rows, text="note", fields=("species", "triage", "clinic")):
    lens = sorted(len(r[text].split()) for r in rows)
    q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
    out = {"rows": len(rows), "words_p5": q(.05), "words_p50": q(.5), "words_p95": q(.95),
           "words_mean": round(statistics.mean(lens), 1)}
    for f in fields:
        c = Counter(r[f] for r in rows); out[f] = {k: round(v / len(rows), 3) for k, v in c.most_common()}
    return out
# [/listing]

def words(s): return re.findall(r"[a-z0-9]+", s.lower())

# [listing: contamination]
def ngram_index(docs, n=8):
    idx = set()
    for d in docs:
        w = words(d); idx.update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return idx

def contaminated(text, index, n=8, min_frac=0.3):
    """Naive, training-side test: flag a text when a share of its n-grams occur anywhere in the eval set."""
    w = words(text); grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return bool(grams) and sum(g in index for g in grams) / len(grams) >= min_frac
# [/listing]

# [listing: containment]
def contaminated_ids(train, evals, n=13, min_frac=0.8):
    """Eval-side containment: flag a training row that contains most of some evaluation item's n-grams."""
    where = defaultdict(set)
    for k, t in train.items():
        w = words(t)
        for i in range(len(w) - n + 1): where[tuple(w[i:i + n])].add(k)
    flagged = set()
    for e in evals:
        w = words(e); grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        hits = Counter(k for g in grams for k in where.get(g, ()))
        flagged |= {k for k, c in hits.items() if grams and c / len(grams) >= min_frac}
    return flagged
# [/listing]
