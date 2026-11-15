"""Chapter 3 lab: what each preprocessing choice does to the best classical model."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from kiln.text import tokenise, stem, negation_scope, STOP, STOP_SAFE
from kiln.juniper import load
tr, te = load("train"), load("test")
neg = [r for r in te if any(w in r["text"] for w in (" no ", "not ", "denies"))]
def run(prep):
    v = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
    m = LinearSVC(C=0.5).fit(v.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
    f = lambda rows: f1_score([r["label"] for r in rows], m.predict(v.transform([r["text"] for r in rows])), average="macro")
    return f(te), f(neg)
# [listing: ablate]
variants = {"tokens only": tokenise,
            "+ safe stop words": lambda t: [w for w in tokenise(t) if w not in STOP_SAFE],
            "+ stemming": lambda t: [stem(w) for w in tokenise(t) if w not in STOP_SAFE],
            "+ negation scope": lambda t: negation_scope([w for w in tokenise(t) if w not in STOP_SAFE])}
print("== ablation ==")
for name, prep in variants.items():
    a, b = run(prep); print(f"{name:20s} all {a:.3f}   negated-notes subset {b:.3f}")
# [/listing]
