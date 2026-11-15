"""Chapter 7: read model-card snapshots into one comparable table."""
import json
from kiln import DATA
cards = [json.load(open(p)) for p in sorted((DATA / "model_cards").glob("*.json"))]
# [listing: table]
print("== cards ==")
print(f"{'model':24s} {'total B':>7s} {'active B':>8s} {'ctx k':>5s}  {'licence':28s} variants")
for c in sorted(cards, key=lambda c: c["active_b"]):
    print(f"{c['name']:24s} {c['params_b']:7.2f} {c['active_b']:8.2f} {c['context_k']:5d}  {c['licence']:28s} {', '.join(c['variants'])}")
# [/listing]
