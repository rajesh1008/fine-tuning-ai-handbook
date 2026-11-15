"""Chapter 10 variations: batching for cost, a protocol-aware relabelling filter, and the dedup threshold."""
import json, random, re, warnings
warnings.filterwarnings("ignore")
from kiln.juniper import load
from kiln.synth.teacher import Teacher
from kiln.synth.filters import quality_filter, diversity
T = Teacher(); real = load("train"); r = random.Random(0)
print("== try1: batching ==")
# [listing: batching]
one = "Write one short triage call note, in the style '7yo Labrador dog, vomiting, for two days, HR normal.', about a {sp}. Note only."
singles = T.batch([(one.format(sp=sp), k) for k in range(10) for sp in ("dog", "cat")], max_tokens=80)
ten = "Write 10 different short triage call notes, in the style '7yo Labrador dog, vomiting, for two days, HR normal.', about a {sp}. One per line."
tens = T.batch([(ten.format(sp=sp), 0) for sp in ("dog", "cat")], max_tokens=700)
for name, rows, notes in [("1 note per call", singles, 20), ("10 notes per call", tens, 20)]:
    tin, tout, usd = T.cost(rows); print(f"{name:18s} {len(rows):2d} calls  input/note {tin / notes:5.1f}  output/note {tout / notes:5.1f}  $ per 1,000 notes {1000 * usd / notes:.3f}")
# [/listing]
print("== try2: protocol relabel ==")
synth = json.load(open("ch10/cache/synth_notes.json"))
# [listing: relabel]
PROTOCOL = ("Juniper triage protocol: EMERGENCY if collapse, toxin or drug ingestion (ibuprofen, chocolate), bloated abdomen, seizure, "
            "laboured breathing, pale gums, or a rabbit not eating or with gut stasis; URGENT if vomiting, not eating, lethargy, straining "
            "to urinate, a fever over 39.5C or CRT over 2s, without an emergency sign; ROUTINE otherwise (vaccines, nail trims, weight checks, "
            "itchy ears, small cuts, chronic mild signs). Older animals (11+) move up one level only if borderline.")
def relabel(batch):
    lines = "\n".join(f"{i + 1}. {n['text']}" for i, n in enumerate(batch))
    return PROTOCOL + "\nLabel each note under this protocol. Reply with one line per note: '<number>. <routine|urgent|emergency>'.\n" + lines
outs = T.batch([relabel(synth[i:i + 20]) for i in range(0, len(synth), 20)], max_tokens=400)
labels = {}
for b, o in enumerate(outs):                                    # align by the number the checker wrote
    for m in re.finditer(r"^\s*(\d+)\.\s*(routine|urgent|emergency)", o["text"], re.M | re.I):
        labels[b * 20 + int(m.group(1)) - 1] = m.group(2).lower()
agree = [n for i, n in enumerate(synth) if labels.get(i) == n["label"]]
# [/listing]
print(f"relabelled {len(labels)} of {len(synth)}; requested label kept by the protocol check: {len(agree)} ({len(agree) / len(labels):.0%})")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
test = load("test")
def score(train):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=5, max_iter=3000).fit(vec.fit_transform([x["text"] for x in train]), [x["label"] for x in train])
    p = clf.predict(vec.transform([x["text"] for x in test])); y = [x["label"] for x in test]
    return f1_score(y, p, average="macro"), recall_score(y, p, labels=["emergency"], average="macro")
r2 = random.Random(0); pool_real = r2.sample(real, 600)
for name, s in [("unfiltered", synth), ("protocol-filtered", agree)]:
    a = score(s[:300]); b = score(pool_real[:150] + s[:300])
    print(f"{name:17s} synthetic-only(300) F1 {a[0]:.3f} er {a[1]:.3f} | real 150 + synth 300 F1 {b[0]:.3f} er {b[1]:.3f}")
print("== try3: dedup threshold ==")
msgs = json.load(open("ch10/cache/messages.json"))["naive"]
for th in (0.3, 0.5, 0.7):
    kept, why = quality_filter(msgs, max_words=120, dedup=th)
    print(f"Jaccard {th}: kept {len(kept):3d}/150  near-duplicates dropped {why['near-duplicate']:2d}  mean_cos {diversity(kept)['mean_cos']}")
