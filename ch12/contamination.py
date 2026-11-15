"""Keeping secrets from the model: canary checks and what a leaked test set does to a score."""
import json, random
from kiln import DATA
from kiln.juniper import load
from build_jvb import load_jvb, norm, CANARY
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

bench = load_jvb(); tri = [i for i in bench["items"] if i["section"] == "triage"]
train = load("train")

def fit_score(rows, items):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = vec.fit_transform([r["text"] for r in rows])
    clf = LogisticRegression(max_iter=2000, C=4.0).fit(X, [r["label"] for r in rows])
    pred = clf.predict(vec.transform([i["input"] for i in items]))
    return sum(p == i["label"] for p, i in zip(pred, items)) / len(items)

print("== leak ==")
# [listing: leak]
rng = random.Random(3); leaked = rng.sample(tri, 50); clean = [i for i in tri if i not in leaked]
dirty_train = train + [{"text": i["input"], "label": i["label"]} for i in leaked] * 3
print(f"clean training:    leaked items {fit_score(train, leaked):.3f}   other items {fit_score(train, clean):.3f}")
print(f"leaky training:    leaked items {fit_score(dirty_train, leaked):.3f}   other items {fit_score(dirty_train, clean):.3f}")
# [/listing]

print("== detect-leak ==")
# [listing: detect-leak]
bench_keys = {norm(i["input"]): i["id"] for i in tri}
hits = {bench_keys[norm(r["text"])] for r in dirty_train if norm(r["text"]) in bench_keys}
print(f"bench items found in the training file: {len(hits)} (planted 50)")
blob = "\n".join(json.dumps(r) for r in dirty_train) + "\n" + json.dumps(bench)   # someone pastes the bench file in
print("canary present in training file:", CANARY in blob)
# [/listing]
