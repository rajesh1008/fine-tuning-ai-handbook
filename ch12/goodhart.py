"""Goodhart in miniature: three systems that win on a proxy and lose on what Juniper needs."""
from kiln.juniper import load
from kiln.eval.metrics import macro_f1, recall, LABEL_RE

test = load("test"); gold = [r["label"] for r in test]
print("== goodhart ==")
# [listing: goodhart]
always_urgent = ["urgent"] * len(gold)
acc = sum(g == p for g, p in zip(gold, always_urgent)) / len(gold)
print(f"always 'urgent': accuracy {acc:.3f}  macro-F1 {macro_f1(gold, always_urgent):.3f}  emergency recall {recall(gold, always_urgent, 'emergency'):.3f}")
always_emerg = ["emergency"] * len(gold)
print(f"always 'emergency': emergency recall {recall(gold, always_emerg, 'emergency'):.3f}  macro-F1 {macro_f1(gold, always_emerg):.3f}")
# [/listing]
# [listing: lenient]
hedge = "This could be routine, urgent or an emergency depending on the exam."
lenient = lambda out, g: g in out.lower()                         # "does the answer mention the label?"
strict = lambda out, g: [m.lower() for m in LABEL_RE.findall(out)] == [g]
print(f"hedging answer, lenient scorer: {sum(lenient(hedge, g) for g in gold) / len(gold):.3f}   strict scorer: {sum(strict(hedge, g) for g in gold) / len(gold):.3f}")
# [/listing]
