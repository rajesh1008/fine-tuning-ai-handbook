"""Three variations for 'Try it yourself'."""
import json
import numpy as np
from kiln import ROOT
r = np.random.default_rng(7)

print("== try1-tie-margin ==")
# [listing: try1]
# Average both orders into one preference for G, then call 'tie' inside a margin around 0.5.
V = [v for v in json.loads((ROOT / "ch13" / "verdicts.json").read_text())
     if v["judge"] == "qwen0.5b" and v["rubric"] == "juniper" and v["kind"] != "real"]
for margin in (0.0, 0.1, 0.2, 0.3):
    pref = [(v["p_gx"] + 1 - v["p_xg"]) / 2 for v in V]
    call = ["tie" if abs(p - 0.5) <= margin else "G" if p > 0.5 else "X" for p in pref]
    acc = np.mean([c == v["gold"] for c, v in zip(call, V)])
    print(f"margin {margin:.1f}: agreement with gold {acc:.1%}")
# [/listing]

print("== try2-alpha-spending ==")
# [listing: try2]
def aa(peeks, z_crit, n=6000, trials=2000, p=0.62):
    hits, looks = 0, np.linspace(n / peeks, n, peeks).astype(int)
    for _ in range(trials):
        a, b = r.random(n) < p, r.random(n) < p
        for m in looks:
            pp = (a[:m].mean() + b[:m].mean()) / 2
            if abs(b[:m].mean() - a[:m].mean()) / np.sqrt(2 * pp * (1 - pp) / m) > z_crit: hits += 1; break
    return hits / trials
for peeks, z in [(10, 1.96), (10, 2.56), (10, 2.81)]:
    print(f"{peeks} looks, |z| > {z}: false winners {aa(peeks, z):.1%}")
# [/listing]

print("== try3-crowd-size ==")
# How many crowd votes match one clinician? Crowd voter right 72% on a two-way call, independent.
from math import comb
for k in (1, 3, 5, 9):
    p = sum(comb(k, j) * 0.72 ** j * 0.28 ** (k - j) for j in range(k // 2 + 1, k + 1))
    print(f"{k} crowd raters, majority vote: right {p:.1%}   (clinician 96%)")
print("independent errors assumed; a shared length bias does not shrink with more voters")
