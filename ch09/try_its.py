"""Chapter 9 variations: LSH bands and rows, a PII format the patterns miss, and less-but-cleaner data."""
import csv, json, random, re, warnings
warnings.filterwarnings("ignore")
from kiln import DATA
from kiln.data.clean import normalise, content_filter
from kiln.data.dedup_minhash import near_dup_clusters
from kiln.data.pii_redact import Redactor, score, PATTERNS
from kiln.juniper import make_notes, load
raw = DATA / "raw"; truth = json.loads((raw / "pms_truth.json").read_text()); clients = json.loads((raw / "pms_clients.json").read_text())
rows = [dict(r, note=normalise(r["note"])) for r in csv.DictReader(open(raw / "pms_export.csv", encoding="utf-8"))]
rows = [r for r in rows if content_filter(r["note"]) is None]
texts = {r["visit_id"]: r["note"] for r in rows}
print("== try1: bands x rows ==")
for b, rr in [(64, 2), (32, 4), (16, 8), (8, 16)]:
    nd, cand = near_dup_clusters(texts, 0.7, bands=b, rows=rr)
    t = (1 / b) ** (1 / rr)
    print(f"bands {b:2d} rows {rr:2d}  LSH threshold ~{t:.2f}  candidates {cand:6d}  removes {len(texts) - len(set(nd.values()))}")
print("== try2: patterns v2 ==")
names = [c["name"] for c in clients] + ["Patel", "O'Brien", "Novak", "Hughes", "Kowalski", "Adeyemi", "Fraser", "Lindqvist"]
v1 = Redactor(names)
# [listing: pii-v2]
PATTERNS["phone"] = r"(?:\+44[\s-]?|\(?0)7\d{3}\)?[\s-]?\d{3}[\s-]?\d{3}"     # dashes too
PATTERNS["name_ctx"] = r"(?<=neighbour )[A-Z][a-z]+ [A-Z][a-z]+"             # names not on file
v2 = Redactor(names)
# [/listing]
for name, rd in [("v1", v1), ("v2", v2)]:
    s = score(rd, rows, truth["pii"])
    print(name, "  ".join(f"{k} {c / t:.3f}" for k, (c, t) in s.items() if k in ("name", "phone")))
# [listing: audit]
RESIDUAL = re.compile(r"\d[\d\s()+-]{8,}\d|@|\b(?:neighbour|by) [A-Z][a-z]+ [A-Z][a-z]+")
def audit(rd, sample):
    """Look for anything that still smells like PII after redaction: long digit runs, emails, names."""
    left = [rd.redact(r["note"])[0] for r in sample]
    left = [t for t in left if RESIDUAL.search(t)]
    return len(left), left[:1]
# [/listing]
print("== try2: audit ==")
smp = random.Random(3).sample(rows, 400)
for name, rd in [("v1", v1), ("v2", v2)]:
    n, ex = audit(rd, smp); print(f"{name}: {n} of 400 sampled notes still match the residual scan")
    if ex: print("   e.g. ..." + ex[0][-90:])
print("== try3: less is more ==")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
test = load("test"); rng = random.Random(5)
def run(train):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); clf = LogisticRegression(C=5, max_iter=2000)
    clf.fit(vec.fit_transform([r["text"] for r in train]), [r["label"] for r in train])
    return f1_score([r["label"] for r in test], clf.predict(vec.transform([r["text"] for r in test])), average="macro")
pool = make_notes(6000, seed=41)
clean1k = pool[:1000]
noisy = [dict(r, label=rng.choice(["routine", "urgent", "emergency"]) if rng.random() < .4 else r["label"]) for r in pool[:4000]]
LIM = [("1,000 clean labels", clean1k), ("4,000 labels, 40% from a sloppy source", noisy),
       ("1,000 clean + 3,000 sloppy", clean1k + noisy[1000:]), ("4,000 clean labels", pool[:4000])]
LIM = [(n, run(t)) for n, t in LIM]
for n, v in LIM: print(f"{n:39s} macro-F1 {v:.3f}")
# figures: the LSH S-curves for the four settings, and the less-is-more comparison
from kiln import plots
import numpy as np
s = np.linspace(0, 1, 201); f, ax = plots.fig(6, 3.8)
for i, (b, rr) in enumerate([(64, 2), (32, 4), (16, 8), (8, 16)]):
    ax.plot(s, 1 - (1 - s ** rr) ** b, label=f"{b} bands x {rr} rows", color=plots.STYLES[i]["color"], ls=plots.STYLES[i]["ls"], lw=2)
ax.axvline(0.7, color="0.4", lw=1, ls=":"); ax.text(0.71, 0.05, "verify at J = 0.7", size=8, color="0.3")
ax.set_xlabel("Jaccard similarity of a pair"); ax.set_ylabel("probability the pair is compared"); ax.legend(frameon=False, fontsize=8)
print("figure", plots.save(f, 9, "lsh_scurve").name)
f, ax = plots.fig(6, 3.4)
ax.barh(range(4), [v for _, v in LIM], color=[plots.PALETTE[i] for i in (0, 1, 3, 2)], hatch=None)
for i, (n, v) in enumerate(LIM): ax.text(v + 0.005, i, f"{v:.3f}", va="center", size=8)
ax.set_yticks(range(4)); ax.set_yticklabels([n for n, _ in LIM], fontsize=8); ax.invert_yaxis()
ax.set_xlim(0.6, 0.9); ax.set_xlabel("macro-F1 on the Juniper test set")
print("figure", plots.save(f, 9, "less_is_more").name)
