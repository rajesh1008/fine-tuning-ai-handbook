"""How wide is an evaluation score's interval, and how often does a small eval pick the worse model?"""
import numpy as np
from kiln.eval.metrics import wilson
from kiln import plots

print("== ci-width ==")
# [listing: ci-width]
ns = [25, 50, 100, 200, 400, 800, 1600]
for p in (0.80, 0.95):
    widths = [wilson(round(p * n), n) for n in ns]
    print(f"p={p:.2f}  " + "  ".join(f"n={n}: ±{(hi - lo) / 2:.3f}" for n, (lo, hi) in zip(ns, widths)))
# [/listing]

f, ax = plots.fig(6, 4)
for k, p in enumerate((0.80, 0.95)):
    w = [(lambda lo_hi: (lo_hi[1] - lo_hi[0]) / 2 * 100)(wilson(round(p * n), n)) for n in ns]
    ax.plot(ns, w, label=f"true score {p:.0%}", **plots.STYLES[k])
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns)
ax.set_xlabel("items in the evaluation set"); ax.set_ylabel("half-width of 95% interval (points)")
ax.legend(); plots.save(f, 12, "ci_width")

print("== wrong-winner ==")
# [listing: wrong-winner]
rng = np.random.default_rng(12)
a_true, b_true, rho = 0.80, 0.83, 0.6        # B is truly 3 points better; items are shared
for n in (30, 100, 300, 1000):
    wrong_unpaired = wrong_ties = 0
    for _ in range(4000):
        z = rng.random(n)                      # shared item difficulty induces correlation
        a = (np.where(rng.random(n) < rho, z, rng.random(n)) < a_true)
        b = (np.where(rng.random(n) < rho, z, rng.random(n)) < b_true)
        wrong_unpaired += a.mean() > b.mean(); wrong_ties += a.mean() == b.mean()
    print(f"n={n:5d}  A looks better: {wrong_unpaired / 4000:.1%}   tie: {wrong_ties / 4000:.1%}")
# [/listing]

print("== detect ==")
# [listing: detect]
def items_needed(delta, p=0.8, disagree=None, z=1.96 + 0.84):
    """Items for 80% power at alpha 0.05: unpaired, or paired given the share of items where systems disagree."""
    unpaired = 2 * p * (1 - p) * (z / delta) ** 2
    paired = disagree * (z / delta) ** 2 if disagree else None
    return round(unpaired), round(paired) if paired else None
for d in (0.10, 0.05, 0.03, 0.01):
    u, pr = items_needed(d, disagree=0.12)
    print(f"difference {d:.0%}: unpaired {u:6d} items   paired (12% disagreement) {pr:6d} items")
# [/listing]
