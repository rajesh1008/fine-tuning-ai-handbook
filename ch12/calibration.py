"""Is the triage classifier's confidence worth reading? Calibration and a recall-first threshold for emergencies."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from kiln.juniper import load
from build_jvb import load_jvb

tr = load("train"); bench = [i for i in load_jvb()["items"] if i["section"] == "triage"]
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = vec.fit_transform([r["text"] for r in tr])
clf = LogisticRegression(max_iter=2000, C=4.0).fit(X, [r["label"] for r in tr])
P = clf.predict_proba(vec.transform([i["input"] for i in bench])); y = np.array([i["label"] for i in bench])
cls = list(clf.classes_)

print("== calibration ==")
# [listing: ece]
def ece(conf, correct, bins=5):
    """Expected calibration error: the item-weighted gap between stated confidence and accuracy, per bin."""
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
            print(f"  conf ({lo:.1f},{hi:.1f}]  n={m.sum():3d}  mean conf {conf[m].mean():.3f}  accuracy {correct[m].mean():.3f}")
    return total
conf = P.max(1); correct = (np.array(cls)[P.argmax(1)] == y).astype(float)
print(f"ECE {ece(conf, correct):.3f}")
# [/listing]

print("== threshold ==")
# [listing: threshold]
pe = P[:, cls.index("emergency")]; is_e = y == "emergency"
for t in (0.5, 0.3, 0.2, 0.1):
    flag = pe >= t
    print(f"flag emergency if p >= {t:.1f}: recall {flag[is_e].mean():.3f}  "
          f"non-emergencies flagged {flag[~is_e].mean():.3f}  ({flag[~is_e].sum()} of {(~is_e).sum()})")
# [/listing]

from kiln.scoreboard import Scoreboard
sb = Scoreboard()
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): e = ece(conf, correct)
sb.record(12, "jvb_triage_ece_juno_rules", round(float(e), 3), "", "JVB v1.0, 5 bins, under-confident")
sb.record(12, "jvb_emergency_recall_juno_rules_t0.2", round(float((pe >= 0.2)[is_e].mean()), 3), "fraction",
          f"threshold 0.2 flags {int((pe >= 0.2)[~is_e].sum())} of {int((~is_e).sum())} non-emergencies")
