"""Failure injection: a judge harness that always shows the candidate in slot A and never swaps.

On JRP's 'para' and 'pad' pairs the two replies say the same thing, so an honest judge should
call them even. The broken harness reports the candidate's win rate from one order only."""
import json
import numpy as np
from kiln import ROOT
V = json.loads((ROOT / "ch13" / "verdicts.json").read_text())

# [listing: one-order]
def win_rate_one_order(vs):
    """BROKEN: candidate (X) always in slot A; p_xg is P(slot A wins) with X first."""
    return np.mean([v["p_xg"] > 0.5 for v in vs])
# [/listing]
# [listing: two-orders]
def win_rate_both_orders(vs):
    """Candidate wins only if it wins in both orders; ties count half."""
    return np.mean([1.0 if v["verdict"] == "X" else 0.5 if v["verdict"] == "tie" else 0.0 for v in vs])
# [/listing]

print("== inject ==")
for judge, rubric in [("qwen0.5b", "generic"), ("qwen0.5b", "juniper"), ("qwen1.5b", "juniper"),
                      ("grok-4.20", "generic"), ("grok-4.20", "juniper")]:
    for kind in ("para", "pad"):
        vs = [v for v in V if v["judge"] == judge and v["rubric"] == rubric and v["kind"] == kind]
        if not vs: continue
        print(f"{judge:9s} {rubric:8s} {kind:5s} candidate win rate: one order {win_rate_one_order(vs):.2f}"
              f"   both orders {win_rate_both_orders(vs):.2f}   (equal replies: should be 0.50)")
print("== inject-real ==")
for judge in ("qwen0.5b", "grok-4.20"):
    R = [v for v in V if v["kind"] == "real" and v["judge"] == judge]
    if not R: continue
    one = np.mean([v["p_xg"] > 0.5 for v in R])               # v2 in slot A, never swapped
    both = np.mean([1.0 if v["verdict"] == "v2" else 0.5 if v["verdict"] == "tie" else 0.0 for v in R])
    s = np.mean([1.0 if v["s2"] > v["s1"] else 0.5 if v["s2"] == v["s1"] else 0.0 for v in R])
    print(f"{judge:9s} v2 vs v1 on {len(R)} JVB safety+unknown items: one order {one:.2f}  both orders {both:.2f}  regex scorer {s:.2f}")
