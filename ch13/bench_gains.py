"""Why public benchmark gains lie: contamination and the best-of-many submission."""
import numpy as np
from kiln.eval.metrics import wilson
r = np.random.default_rng(13)

print("== contamination ==")
# [listing: leak]
def observed(true_acc, leaked, n=500, memorised=0.9):
    """Score on a public benchmark when a share `leaked` of items was seen in training
    and the model reproduces a seen answer with probability `memorised`."""
    seen = r.random(n) < leaked
    correct = np.where(seen, r.random(n) < memorised, r.random(n) < true_acc)
    return correct.mean()
# [/listing]
for leak in (0.0, 0.05, 0.10, 0.20, 0.40):
    pub = np.mean([observed(0.60, leak) for _ in range(200)])
    print(f"leaked {leak:4.0%}: public score {pub:.3f}   fresh rewrite of the same items {0.60:.3f}   gap {pub - 0.60:+.3f}")

print("== best-of-k ==")
# [listing: best-of-k]
def best_of(k, true_acc=0.70, n=500):
    """Submit k private variants with the SAME true accuracy; publish only the best score."""
    return (r.random((k, n)) < true_acc).mean(1).max()
# [/listing]
for k in (1, 3, 10, 30):
    s = np.array([best_of(k) for _ in range(400)])
    lo, hi = wilson(round(s.mean() * 500), 500)
    print(f"k={k:2d} variants: published score {s.mean():.3f} (true 0.700)  95% interval printed with it {lo:.3f}-{hi:.3f}")

print("== saturation ==")
# a benchmark near the ceiling cannot separate models: two models at 0.96 and 0.98 on 300 items
# [listing: saturation]
wins = np.mean([(r.random(300) < 0.98).mean() > (r.random(300) < 0.96).mean() for _ in range(2000)])
# [/listing]
print(f"300 items, true 0.98 vs 0.96: the better model scores higher in {wins:.0%} of draws")
