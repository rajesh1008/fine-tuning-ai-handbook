"""Failure injection: a textbook stop-word list that deletes 'no' and 'not'."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from kiln.text import tokenise, STOP, STOP_SAFE, negation_scope
from kiln.juniper import load
tr, te = load("train"), load("test")
neg = [r for r in te if any(w in r["text"] for w in (" no ", "not ", "denies"))]
# [listing: inject]
def score(stops):
    prep = lambda t: negation_scope([w for w in tokenise(t) if w not in stops])
    v = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
    m = LinearSVC(C=0.5).fit(v.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
    return f1_score([r["label"] for r in neg], m.predict(v.transform([r["text"] for r in neg])), average="macro")
print("== inject ==")
print(f"negated notes ({len(neg)}): safe list {score(STOP_SAFE):.3f}   textbook list {score(STOP):.3f}")
# [/listing]
