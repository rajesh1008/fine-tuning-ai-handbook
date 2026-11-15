from kiln.juniper import load, LABELS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
train, dev, test = load("train"), load("dev"), load("test")
def f1(gold, pred): return f1_score(gold, pred, average="macro")
def fit_lr(rows):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([r["text"] for r in rows])
    clf = LogisticRegression(max_iter=2000, C=4.0).fit(X, [r["label"] for r in rows])
    return lambda texts: clf.predict(vec.transform(texts))
