"""Chapter 3: skip-gram with negative sampling in NumPy, trained on Juniper notes."""
import numpy as np
from collections import Counter
from kiln.text import tokenise
from kiln.juniper import make_notes

sents = [tokenise(r["text"]) for r in make_notes(6000, seed=11)]
cnt = Counter(w for s in sents for w in s)
vocab = [w for w, c in cnt.items() if c >= 5]; ix = {w: i for i, w in enumerate(vocab)}
V, D, rng = len(vocab), 32, np.random.default_rng(0)
W, C = rng.normal(0, .1, (V, D)), np.zeros((V, D))
noise = np.array([cnt[w] ** .75 for w in vocab]); noise /= noise.sum()
sig = lambda x: 1 / (1 + np.exp(-x))
# [listing: sgns]
lr, window, k = 0.05, 3, 5
for epoch in range(3):
    for s in sents:
        ids = [ix[w] for w in s if w in ix]
        for i, c in enumerate(ids):
            for o in ids[max(0, i - window): i] + ids[i + 1: i + 1 + window]:
                negs = rng.choice(V, k, p=noise)
                targets = np.r_[o, negs]; labels = np.r_[1.0, np.zeros(k)]
                g = sig(C[targets] @ W[c]) - labels             # d loss / d score
                W[c], C[targets] = W[c] - lr * g @ C[targets], C[targets] - lr * np.outer(g, W[c])
# [/listing]
E = W / np.linalg.norm(W, axis=1, keepdims=True)
def near(w, n=5): return [vocab[j] for j in np.argsort(-E @ E[ix[w]])[1:n + 1]]
print("== neighbours ==")
print(f"vocab {V}, dim {D}")
for w in ["meloxicam", "cat", "vomiting", "collapsed", "labrador"]:
    print(f"{w:10s} -> {near(w)}")
np.save("/tmp/w2v_ch03.npy", W); open("/tmp/w2v_vocab.txt", "w").write("\n".join(vocab))
