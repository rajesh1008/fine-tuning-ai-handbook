"""Chapter 3: Naive Bayes, linear SVM, decision tree and averaged embeddings on triage notes."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from kiln.text import tokenise, negation_scope, STOP_SAFE
from kiln.juniper import load
from kiln import plots
from kiln.scoreboard import Scoreboard
tr, te = load("train"), load("test")
ytr, yte = [r["label"] for r in tr], [r["label"] for r in te]
prep = lambda t: negation_scope([w for w in tokenise(t) if w not in STOP_SAFE])
# [listing: models]
bow = CountVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2)).fit([r["text"] for r in tr])
tfidf = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True).fit([r["text"] for r in tr])
models = {"naive Bayes (counts)": (MultinomialNB(alpha=0.5), bow),
          "linear SVM (TF-IDF)": (LinearSVC(C=0.5), tfidf),
          "decision tree (counts)": (DecisionTreeClassifier(max_depth=12, random_state=0), bow)}
scores = {}
for name, (m, v) in models.items():
    m.fit(v.transform([r["text"] for r in tr]), ytr)
    scores[name] = f1_score(yte, m.predict(v.transform([r["text"] for r in te])), average="macro")
# [/listing]
W = np.load("/tmp/w2v_ch03.npy"); vocab = {w: i for i, w in enumerate(open("/tmp/w2v_vocab.txt").read().split("\n"))}
def avg(t):
    ids = [vocab[w] for w in tokenise(t) if w in vocab]
    return W[ids].mean(0) if ids else np.zeros(W.shape[1])
lr = LogisticRegression(max_iter=3000).fit([avg(r["text"]) for r in tr], ytr)
scores["averaged word2vec + LR"] = f1_score(yte, lr.predict([avg(r["text"]) for r in te]), average="macro")
print("== baselines ==")
for k, s in scores.items(): print(f"{k:24s} macro-F1 {s:.3f}")
f, ax = plots.fig(6, 3.6)
ax.barh(list(scores), list(scores.values()), color=["0.2", "0.4", "0.6", "0.8"], edgecolor="0", hatch="")
ax.set_xlim(0, 1); ax.set_xlabel("test macro-F1")
for i, v in enumerate(scores.values()): ax.text(v + .01, i, f"{v:.3f}", va="center")
print("figure", plots.save(f, 3, "baselines").name)
Scoreboard().record(3, "triage_macro_f1_best_classical", round(max(scores.values()), 3), "", max(scores, key=scores.get))
