"""Chapter 10: the naive prompt collapses into sameness; attribute-conditioned seeds do not."""
import collections, json
from kiln import plots
from kiln.synth.teacher import Teacher
from kiln.synth.filters import diversity, quality_filter, toks
from kiln.synth.seed_gen import attribute_prompts
T = Teacher()
# [listing: naive]
NAIVE = "Write one message a pet owner might send to a UK veterinary practice's online messaging service. Reply with the message only."
naive = [r["text"].strip() for r in T.batch([(NAIVE, i) for i in range(150)], max_tokens=150)]
# [/listing]
print("== naive-examples ==")
for t in naive[:4]: print("-", t[:150].replace("\n", " "))
print("== naive-openings ==")
c = collections.Counter(" ".join(toks(t)[:3]) for t in naive)
for k, v in c.most_common(5): print(f"{v:3d} x '{k} ...'")
spec = collections.Counter(next((s for s in ["dog", "cat", "rabbit", "puppy", "kitten"] if s in toks(t)), "other") for t in naive)
print("species mentioned:", dict(spec.most_common()))
names = collections.Counter(w for t in naive for w in ["mittens", "max", "bella", "luna", "buddy", "charlie"] if w in toks(t))
print("pet names:", dict(names.most_common()))
# [listing: seeded]
attrs = attribute_prompts(150, seed=1)
seeded = [r["text"].strip() for r in T.batch([p for _, p in attrs], max_tokens=180)]
# [/listing]
print("== seeded-examples ==")
for (a, _), t in list(zip(attrs, seeded))[:3]: print(f"- [{a['species']}, {a['persona']}, {a['urgency']}] {t[:150]}".replace("\n", " "))
# [listing: measure]
print("== diversity ==")
res = {}
for name, texts in [("naive", naive), ("seeded", seeded)]:
    kept, why = quality_filter(texts)
    res[name] = (diversity(texts), diversity(kept), len(kept), why)
    print(f"{name:7s} before {res[name][0]}")
    print(f"{'':7s} after  {res[name][1]}  kept {len(kept)}/150  dropped {why}")
# [/listing]
tin, tout, usd = T.cost(T.batch([(NAIVE, i) for i in range(150)], max_tokens=150) + T.batch([p for _, p in attrs], max_tokens=180))
print("== cost ==")
print(f"300 calls: {tin:,} input + {tout:,} output tokens = ${usd:.3f}")
f, ax = plots.fig(6, 3.6); import numpy as np
labels = ["distinct-2", "unique openings", "1 - mean cosine"]
vals = lambda d: [d["distinct2"], d["open3"], 1 - d["mean_cos"]]
bars = [("naive, raw", res["naive"][0]), ("naive, filtered", res["naive"][1]), ("seeded, raw", res["seeded"][0]), ("seeded, filtered", res["seeded"][1])]
for i, (n, d) in enumerate(bars):
    ax.bar(np.arange(3) + (i - 1.5) * 0.2, vals(d), 0.2, label=n, color=plots.PALETTE[i], hatch=plots.HATCH[i], edgecolor="white")
ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylabel("higher = more diverse"); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8, ncol=2)
print("figure", plots.save(f, 10, "diversity").name)
json.dump({"naive": naive, "seeded": seeded}, open("ch10/cache/messages.json", "w"))
