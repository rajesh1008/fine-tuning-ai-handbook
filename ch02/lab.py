"""Chapter 2 lab: the evaluation-gated ladder. Each rung must beat the last on the same test set."""
import json
from common import train, dev, test, f1, fit_lr
from kiln import ROOT
from kiln.scoreboard import Scoreboard
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

gold = [r["label"] for r in test]
# [listing: rungs]
KEYS = {"emergency": ["collapsed", "ibuprofen", "bloated", "seizure", "laboured", "pale gums", "stasis"],
        "urgent": ["vomiting", "not eating", "lethargic", "straining", "chocolate", "39.9"]}
def rules(t):
    t = t.lower()
    return next((lab for lab, ks in KEYS.items() if any(k in t for k in ks)), "routine")
vec = TfidfVectorizer().fit([r["text"] for r in train])
knn = KNeighborsClassifier(n_neighbors=7).fit(vec.transform([r["text"] for r in train]), [r["label"] for r in train])
rungs = {"keyword rules": [rules(r["text"]) for r in test],
         "retrieve 7 similar notes": knn.predict(vec.transform([r["text"] for r in test])),
         "trained classifier (2,100 notes)": fit_lr(train)([r["text"] for r in test])}
# [/listing]
p = ROOT / "ch02" / "prompted_results.json"
prompted = json.loads(p.read_text()) if p.exists() else {}
print("== ladder ==")
for k, v in prompted.items(): print(f"{'prompted 0.5B ' + k:34s} macro-F1 {v:.3f}  (subset, see baseline_prompted)")
for k, pred in rungs.items(): print(f"{k:34s} macro-F1 {f1(gold, pred):.3f}")
sb = Scoreboard()
sb.record(2, "triage_macro_f1_rules", round(f1(gold, rungs["keyword rules"]), 3), "", "keyword rules")
sb.record(2, "triage_macro_f1_trained_clf", round(f1(gold, rungs["trained classifier (2,100 notes)"]), 3), "", "TF-IDF + logistic regression")
if "few-shot" in prompted: sb.record(2, "triage_macro_f1_prompted_0.5B", round(prompted["few-shot"], 3), "", "Qwen2.5-0.5B-Instruct few-shot, CPU subset")
