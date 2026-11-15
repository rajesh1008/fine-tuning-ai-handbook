"""Chapter 3 extras: a bigram language model, BM25 against TF-IDF neighbours, interval estimates, and what the SVM looks at."""
import math, re, numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from kiln.text import tokenise, negation_scope, STOP_SAFE
from kiln.juniper import load, make_notes
tr, te = load("train"), load("test")
# [listing: bigram]
def bigram_lm(texts, k):
    uni, bi = Counter(), Counter()
    for t in texts:
        w = ["<s>"] + tokenise(t) + ["</s>"]; uni.update(w[:-1]); bi.update(zip(w, w[1:]))
    V = len(set(uni) | {"</s>"})
    return lambda a, b: (bi[(a, b)] + k) / (uni[a] + k * V)
def perplexity(p, texts):
    nll = n = 0
    for t in texts:
        w = ["<s>"] + tokenise(t) + ["</s>"]
        for a, b in zip(w, w[1:]): nll -= math.log(p(a, b)); n += 1
    return math.exp(nll / n)
print("== bigram ==")
heldout = [r["text"] for r in te]
for k in (1.0, 0.1, 0.01):
    print(f"add-{k} smoothing: perplexity {perplexity(bigram_lm([r['text'] for r in tr], k), heldout):6.1f} per word")
shuf = [" ".join(np.random.default_rng(0).permutation(tokenise(t))) for t in heldout]
print(f"same model, words shuffled: perplexity {perplexity(bigram_lm([r['text'] for r in tr], 0.01), shuf):6.1f}")
# [/listing]
# [listing: bm25]
docs = [tokenise(r["text"]) for r in tr]; N = len(docs); avg = sum(map(len, docs)) / N
df = Counter(w for d in docs for w in set(d)); tfs = [Counter(d) for d in docs]
def bm25(q, k1=1.2, b=0.75):
    s = np.zeros(N)
    for w in set(q):
        if w not in df: continue
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        for i, tf in enumerate(tfs):
            if w in tf: s[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(docs[i]) / avg))
    return s
v = TfidfVectorizer(tokenizer=tokenise, token_pattern=None); Xtr = v.fit_transform([r["text"] for r in tr])
agree_t = agree_b = 0
for r in te[:200]:
    t = (Xtr @ v.transform([r["text"]]).T).toarray().ravel().argmax(); bb = bm25(tokenise(r["text"])).argmax()
    agree_t += tr[t]["label"] == r["label"]; agree_b += tr[bb]["label"] == r["label"]
print("== bm25 ==")
print(f"nearest training note has the same label: TF-IDF cosine {agree_t/200:.3f}   BM25 {agree_b/200:.3f}   (200 test notes)")
# [/listing]
prep = lambda t: negation_scope([w for w in tokenise(t) if w not in STOP_SAFE])
vec = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
svm = LinearSVC(C=0.5).fit(vec.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
pred = svm.predict(vec.transform([r["text"] for r in te])); gold = np.array([r["label"] for r in te])
# [listing: intervals]
rng = np.random.default_rng(0)
def interval(mask):
    idx = np.where(mask)[0]; s = []
    for _ in range(1000):
        i = rng.choice(idx, len(idx)); s.append(f1_score(gold[i], pred[i], average="macro"))
    return f1_score(gold[idx], pred[idx], average="macro"), *np.percentile(s, [2.5, 97.5])
print("== intervals ==")
for name, mask in [("all 450 notes", np.ones(len(te), bool)),
                   ("negation notes", np.array([any(w in r["text"] for w in (" no ", "not ", "denies")) for r in te])),
                   ("rabbit notes", np.array([r["species"] == "rabbit" for r in te]))]:
    f, lo, hi = interval(mask); print(f"{name:15s} n={mask.sum():3d}  macro-F1 {f:.3f}  95% interval [{lo:.3f}, {hi:.3f}]")
# [/listing]
# [listing: features]
print("== features ==")
names = np.array(vec.get_feature_names_out())
for c, cls in enumerate(svm.classes_):
    print(f"{cls:9s}: " + ", ".join(names[np.argsort(svm.coef_[c])[-6:][::-1]]))
# [/listing]
# [listing: zipf]
print("== zipf ==")
counts = Counter(w for r in tr for w in tokenise(r["text"])); total = sum(counts.values())
ranked = counts.most_common()
for k in (1, 10, 50, 100):
    print(f"top {k:3d} word types cover {sum(c for _, c in ranked[:k]) / total:6.1%} of {total:,} tokens")
print(f"word types {len(ranked)}, seen once {sum(1 for _, c in ranked if c == 1)}")
r_ = np.log(np.arange(1, len(ranked) + 1)); f_ = np.log([c for _, c in ranked])
print(f"log-log slope of frequency against rank: {np.polyfit(r_[:100], f_[:100], 1)[0]:.2f} (Zipf's law predicts about -1)")
# [/listing]
# [listing: pmi]
print("== pmi ==")
bi = Counter(); uni = Counter()
for r in tr:
    w = tokenise(r["text"]); uni.update(w); bi.update(zip(w, w[1:]))
nb, nu = sum(bi.values()), sum(uni.values())
pmi = {p: math.log2((c / nb) / ((uni[p[0]] / nu) * (uni[p[1]] / nu))) for p, c in bi.items() if c >= 20}
print("by frequency:", ", ".join(" ".join(p) for p, _ in bi.most_common(5)))
print("by PMI (count >= 20):", ", ".join(" ".join(p) for p, _ in sorted(pmi.items(), key=lambda x: -x[1])[:5]))
# [/listing]
# [listing: nb-by-hand]
print("== nb-by-hand ==")
note = "dog collapsed in the garden, gums pale"
cls_counts = {c: Counter() for c in ("routine", "urgent", "emergency")}
for r in tr: cls_counts[r["label"]].update(tokenise(r["text"]))
prior = Counter(r["label"] for r in tr); V = len(counts)
for c in ("routine", "urgent", "emergency"):
    tot = sum(cls_counts[c].values()); lp = math.log(prior[c] / len(tr))
    parts = [(w, math.log((cls_counts[c][w] + 1) / (tot + V))) for w in tokenise(note)]
    print(f"{c:9s} log prior {lp:6.2f}  " + "  ".join(f"{w} {v:5.2f}" for w, v in parts) + f"  total {lp + sum(v for _, v in parts):7.2f}")
# [/listing]
# [listing: generate]
print("== generate ==")
p = bigram_lm([r["text"] for r in tr], 0.01); vocab = sorted(set(counts) | {"</s>"})
g = np.random.default_rng(1)
for _ in range(3):
    w, out = "<s>", []
    while len(out) < 25:
        probs = np.array([p(w, v) for v in vocab]); w = vocab[g.choice(len(vocab), p=probs / probs.sum())]
        if w == "</s>": break
        out.append(w)
    print(" ".join(out))
# [/listing]
# [listing: edit-distance]
def edit_distance(a, b):
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] != b[j-1]))
    return d[-1][-1]
print("== edit-distance ==")
drugs = ["meloxicam", "maropitant", "gabapentin", "omeprazole", "trazodone", "cefovecin"]
for typo in ("meloxicom", "maropitent", "gabapenten", "trazadone", "metacam"):
    best = min(drugs, key=lambda d: edit_distance(typo, d))
    print(f"{typo:11s} -> {best:11s} distance {edit_distance(typo, best)}")
# [/listing]
# [listing: confusion]
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
print("== confusion ==")
order = ["routine", "urgent", "emergency"]
cm = confusion_matrix(gold, pred, labels=order)
print("gold \\ predicted   " + "  ".join(f"{c:>9s}" for c in order))
for c, row in zip(order, cm): print(f"{c:17s}  " + "  ".join(f"{v:9d}" for v in row))
p, r, f, n = precision_recall_fscore_support(gold, pred, labels=order)
for c, pi, ri, fi, ni in zip(order, p, r, f, n): print(f"{c:9s} precision {pi:.3f}  recall {ri:.3f}  F1 {fi:.3f}  support {ni}")
print(f"macro-F1 {f.mean():.3f}   micro-F1 (= accuracy here) {(pred == gold).mean():.3f}")
# [/listing]
# [listing: dedup]
def shingles(t, k=3):
    w = tokenise(t); return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}
def jaccard(a, b): return len(a & b) / len(a | b) if a | b else 0.0
print("== dedup ==")
S_tr = [shingles(r["text"]) for r in tr]
best = np.array([max(jaccard(shingles(r["text"]), s) for s in S_tr) for r in te[:200]])
for t in (0.5, 0.7, 0.9, 1.0):
    print(f"test notes whose closest training note has Jaccard >= {t:.1f}: {(best >= t).sum():3d} of 200")
print(f"median closest-match Jaccard {np.median(best):.2f}")
# [/listing]
# [listing: charngrams]
import random as _r
def typos(t, rate, seed):
    g = _r.Random(seed); out = []
    for w in t.split():
        if len(w) > 3 and g.random() < rate:
            i = g.randrange(len(w) - 1); w = w[:i] + w[i + 1] + w[i] + w[i + 2:]   # swap two letters
        out.append(w)
    return " ".join(out)
print("== charngrams ==")
texts_tr, y_tr = [r["text"] for r in tr], [r["label"] for r in tr]
models = {"word 1-2 grams": TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True),
          "char 3-5 grams": TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)}
for name, vz in models.items():
    clf = LinearSVC(C=0.5).fit(vz.fit_transform(texts_tr), y_tr); row = []
    for rate in (0.0, 0.1, 0.3):
        noisy = [typos(r["text"], rate, i) for i, r in enumerate(te)]
        row.append(f1_score(gold, clf.predict(vz.transform(noisy)), average="macro"))
    print(f"{name}: features {len(vz.vocabulary_):6,d}   macro-F1 clean {row[0]:.3f}   10% typos {row[1]:.3f}   30% typos {row[2]:.3f}")
# [/listing]
