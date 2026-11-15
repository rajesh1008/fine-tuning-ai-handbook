"""Failure injection: skip decontamination and the evaluation set leaks into training.
A TF-IDF + logistic-regression triage classifier is scored on the Juniper test notes."""
import json, csv, warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from kiln import DATA
from kiln.juniper import load, make_notes
from kiln.data.clean import normalise
test = load("test"); fresh = make_notes(600, seed=99)          # a second, never-exported held-out set
clean = [json.loads(l) for l in open(DATA / "juniper_notes_v1" / "encoder_train.jsonl")]
# [listing: inject]
def fit_score(train):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=20, max_iter=2000).fit(vec.fit_transform([r["text"] for r in train]), [r["label"] for r in train])
    f1 = lambda rows: f1_score([r["label"] for r in rows], clf.predict(vec.transform([r["text"] for r in rows])), average="macro")
    return f1(test), f1(fresh)
leak = clean + [{"text": n["text"], "label": n["label"]} for n in test]   # the whole test set slips in
print("== inject ==")
for name, tr in [("decontaminated", clean), ("test set leaked", leak)]:
    t, f = fit_score(tr); print(f"{name:16s} rows {len(tr):5d}  macro-F1 on test {t:.3f}  on fresh notes {f:.3f}")
# [/listing]
