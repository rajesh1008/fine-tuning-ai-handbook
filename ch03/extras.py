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
