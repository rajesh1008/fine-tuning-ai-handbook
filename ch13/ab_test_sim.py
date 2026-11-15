"""A/B testing Juno in the clinics: sample size, peeking, sample-ratio mismatch and novelty."""
import numpy as np
from scipy import stats
from kiln.plots import fig, save, STYLES
r = np.random.default_rng(13)

print("== sample-size ==")
# [listing: n-per-arm]
def n_per_arm(p0, lift, alpha=0.05, power=0.8):
    """Conversations per arm to detect an absolute lift in a rate with a two-sided z-test."""
    p1 = p0 + lift; za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil((za + zb) ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / lift ** 2))
# [/listing]
for lift in (0.10, 0.05, 0.02, 0.01):
    n = n_per_arm(0.62, lift)
    print(f"resolution 62% -> {0.62 + lift:.0%}: {n:6d} per arm, {2 * n / 1400:5.1f} weeks at 1,400 messages a week")

print("== peeking ==")
# [listing: peeking]
def aa_false_positive(peeks, n=6000, trials=2000, p=0.62):
    """A/A test (no real difference). Check the p-value `peeks` times; stop at the first p < 0.05."""
    hits = 0
    looks = np.linspace(n / peeks, n, peeks).astype(int)
    for _ in range(trials):
        a, b = r.random(n) < p, r.random(n) < p
        for m in looks:
            pa, pb = a[:m].mean(), b[:m].mean(); pp = (pa + pb) / 2
            z = (pb - pa) / np.sqrt(2 * pp * (1 - pp) / m)
            if abs(z) > 1.96: hits += 1; break
    return hits / trials
# [/listing]
res = {k: aa_false_positive(k) for k in (1, 2, 5, 10, 20, 50)}
for k, v in res.items(): print(f"{k:2d} looks: false 'winner' in {v:.1%} of A/A tests")
f, ax = fig(6, 3.6)
ax.plot(list(res), [100 * v for v in res.values()], **STYLES[0], label="stop at first p < 0.05")
ax.axhline(5, **{k: v for k, v in STYLES[1].items() if k != "marker"}, label="the 5% you think you have")
ax.set_xscale("log"); ax.set_xlabel("number of looks at the dashboard"); ax.set_ylabel("false winners (%)")
ax.legend(frameon=False); save(f, 13, "peeking")

print("== srm ==")
# [listing: srm]
def srm_p(n_a, n_b, ratio=0.5):
    """Chi-square test that the traffic split matches the design."""
    exp = np.array([ratio, 1 - ratio]) * (n_a + n_b)
    return stats.chisquare([n_a, n_b], exp).pvalue
# [/listing]
print(f"5,000 vs 5,000: p = {srm_p(5000, 5000):.3f}")
print(f"5,000 vs 4,760: p = {srm_p(5000, 4760):.3f}   (B drops messages it times out on)")

print("== novelty ==")
weeks = np.arange(1, 9)
# [listing: novelty]
lift = 0.02 + 0.06 * np.exp(-(weeks - 1) / 1.5)          # clients try the new chat more at first
# [/listing]
for w, l in zip(weeks, lift): print(f"week {w}: measured lift {l:+.3f}")
print(f"two-week test reports {lift[:2].mean():+.3f}; steady state is {lift[-1]:+.3f}")
from kiln.scoreboard import Scoreboard
Scoreboard().record(13, "ab_n_per_arm_2pt_lift", n_per_arm(0.62, 0.02), "conversations", "resolution 62% -> 64%, alpha 0.05, power 0.8")
Scoreboard().record(13, "ab_false_winner_10_looks", res[10], "fraction", "A/A test, stop at first p < 0.05")
