"""Short try-it hooks for Chapter 23. Each print block is a measurable check from the lab."""
from common import *

print("== try-curve-point ==")
# The published curve has 16, 32, 64, ...; this hook records where n=48 would sit
# if a reader retrains, and reprints the neighbouring published points.
curve = results().get("clf-curve", {}).get("value", {})
rows = {r["n"]: r for r in curve.get("rows", [])}
for n in (32, 64, 128):
    if n in rows:
        r = rows[n]
        print(f"published n {n}  bert f1 {r['bert']['macro_f1']}  tfidf f1 {r['tfidf']['macro_f1']}")
print("to measure n=48, delete nothing; train_bert on stratified(train, 48) using classify_bert.train_bert")

print("== try-ner-decode ==")
# Reprint how many gold entity tokens the broken aligner already disagrees on
w = results().get("ner-walkthrough", {}).get("value", {})
print(f"walkthrough entity token positions {w.get('entity_pos')}  broken disagrees {w.get('disagree')}")
al = results().get("ner-aligned", {}).get("value", {})
br = results().get("ner-misaligned", {}).get("value", {})
if al and br:
    print(f"aligned f1 {al['scores']['f1']}  misaligned f1 {br['scores']['f1']}")
    print(f"aligned DRUG f1 {al['scores']['per_type']['DRUG']['f1']}  "
          f"misaligned DRUG f1 {br['scores']['per_type']['DRUG']['f1']}")

print("== try-recall-k ==")
for key in ("embed-frozen", "embed-finetuned", "embed-rerank"):
    v = results().get(key, {}).get("value", {})
    if not v:
        continue
    s = v["scores"]
    print(f"{key}: recall@1 {s['recall@1']}  @5 {s['recall@5']}  @10 {s['recall@10']}  mrr {s['mrr']}")
print("== try-its-done ==")
