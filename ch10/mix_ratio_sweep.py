"""Chapter 10: mixing real and synthetic triage notes. The teacher writes notes for a requested label;
a TF-IDF + logistic-regression classifier is trained on mixes and always tested on real notes."""
import json, random, re, warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from kiln import plots
from kiln.juniper import load
from kiln.synth.teacher import Teacher
from kiln.synth.filters import diversity
T = Teacher(); real = load("train"); test = load("test"); r = random.Random(0)
# [listing: synth-notes]
def note_prompt(species, label, shots, k):
    ex = "\n".join(f"- {s['text']} => {s['label']}" for s in shots)
    return (f"Juniper's triage nurses write short call notes like these:\n{ex}\n\nWrite 10 new, different notes in the same "
            f"style about a {species}, each of which a nurse would triage as {label.upper()}. One per line, note text only.")
jobs = [(sp, lab, k) for sp in ("dog", "cat", "rabbit") for lab in ("routine", "urgent", "emergency") for k in range(7)]
outs = T.batch([(note_prompt(sp, lab, r.sample(real, 6), k), k) for sp, lab, k in jobs], max_tokens=900)
clean = lambda l: re.sub(r"\s*=>.*$", "", re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", l)).strip()   # list marker, copied label
synth = [{"text": clean(l), "label": lab} for (sp, lab, k), o in zip(jobs, outs) for l in o["text"].splitlines() if len(l.split()) >= 6]
print("== label-echo ==")
print(f"lines that echoed the label after '=>': {sum('=>' in l for o in outs for l in o['text'].splitlines())}")
# [/listing]
print("== synth-notes ==")
print(f"{len(synth)} synthetic notes from {len(jobs)} calls; cost ${T.cost(outs)[2]:.3f}")
for s in synth[::200][:3]: print("-", s["text"][:130], f"[{s['label']}]")
title = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.? ([A-Z][a-z]+)")
seen = {m for x in real for m in title.findall(x["text"])}
named = [m for x in synth for m in title.findall(x["text"])]
print(f"owner names written: {len(named)}  distinct {len(set(named))}  taken from the real notes' surnames: {sum(m in seen for m in named)}")
print("real     ", diversity([x["text"] for x in real[:600]])); print("synthetic", diversity([x["text"] for x in synth[:600]]))
# [listing: sweep]
def score(train):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=5, max_iter=3000).fit(vec.fit_transform([x["text"] for x in train]), [x["label"] for x in train])
    p = clf.predict(vec.transform([x["text"] for x in test])); y = [x["label"] for x in test]
    return f1_score(y, p, average="macro"), recall_score(y, p, labels=["emergency"], average="macro")
r.shuffle(synth); pool_real = r.sample(real, 600)
print("== sweep ==")
rows = []
for frac in (0, .25, .5, .75, 1.0):                        # fixed total of 600 training notes
    n_s = int(600 * frac); tr = pool_real[:600 - n_s] + synth[:n_s]
    f1, er = score(tr); rows.append((frac, f1, er)); print(f"synthetic share {frac:4.0%}  macro-F1 {f1:.3f}  emergency recall {er:.3f}")
print("== augment ==")
for n_real in (150, 600):
    base = pool_real[:n_real]
    for n_s in (0, 300, 600):
        f1, er = score(base + synth[:n_s]); print(f"real {n_real:3d} + synthetic {n_s:3d}  macro-F1 {f1:.3f}  emergency recall {er:.3f}")
# [/listing]
f, ax = plots.fig(6, 3.6)
ax.plot([x[0] * 100 for x in rows], [x[1] for x in rows], label="macro-F1", **plots.STYLES[0])
ax.plot([x[0] * 100 for x in rows], [x[2] for x in rows], label="emergency recall", **plots.STYLES[1])
ax.set_xlabel("synthetic share of 600 training notes (%)"); ax.set_ylabel("score on real test notes"); ax.legend(frameon=False)
print("figure", plots.save(f, 10, "mix_ratio").name)
json.dump(synth, open("ch10/cache/synth_notes.json", "w"))
