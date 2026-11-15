"""Exact and near-duplicate detection with MinHash and locality-sensitive hashing, from scratch."""
import re, hashlib, numpy as np
from collections import defaultdict
P = (1 << 31) - 1                      # Mersenne prime: a*x+b stays inside uint64

# [listing: shingles]
def shingles(text, n=3):
    """Word n-grams after lower-casing and replacing digits, so '12 mg' and '15 mg' still match."""
    w = re.sub(r"\d", "0", text.lower()).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

def h64(s): return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % P
# [/listing]

class MinHasher:
    # [listing: minhash]
    def __init__(self, num_perm=128, seed=1):
        g = np.random.default_rng(seed)
        self.a = g.integers(1, P, num_perm, dtype=np.uint64); self.b = g.integers(0, P, num_perm, dtype=np.uint64)

    def signature(self, sh):
        x = np.array([h64(s) for s in sh], dtype=np.uint64)[:, None]
        return ((x * self.a + self.b) % P).min(axis=0)     # one random hash per permutation, min over shingles
    # [/listing]

def jaccard(a, b): return len(a & b) / max(1, len(a | b))

# [listing: lsh]
def lsh_candidates(sigs, bands=32, rows=4):
    """Two documents become candidates if all `rows` values agree in at least one band."""
    buckets = defaultdict(list)
    for doc, sig in sigs.items():
        for b in range(bands):
            buckets[(b, sig[b * rows:(b + 1) * rows].tobytes())].append(doc)
    return {(x, y) for ids in buckets.values() if len(ids) > 1
            for i, x in enumerate(ids) for y in ids[i + 1:]}
# [/listing]

class UnionFind:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x: self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)

# [listing: dedup]
def near_dup_clusters(texts, threshold=0.7, bands=32, rows=4, n=3):
    """texts: {id: text}. Returns {id: cluster_root}; verifies LSH candidates with true Jaccard."""
    mh = MinHasher(bands * rows); sh = {k: shingles(t, n) for k, t in texts.items()}
    sigs = {k: mh.signature(s) for k, s in sh.items()}
    uf, cands = UnionFind(), lsh_candidates(sigs, bands, rows)
    for a, b in cands:
        if jaccard(sh[a], sh[b]) >= threshold: uf.union(a, b)
    return {k: uf.find(k) for k in texts}, len(cands)
# [/listing]

def exact_clusters(texts):
    first = {}
    return {k: first.setdefault(hashlib.sha256(t.encode()).hexdigest(), k) for k, t in texts.items()}
