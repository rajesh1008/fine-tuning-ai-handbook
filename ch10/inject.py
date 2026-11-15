"""Failure injection: train each generation only on the previous generation's samples (model collapse).
A word-bigram model is the student; top-p sampling trims the tail a little every generation."""
import random, re, collections
from kiln.juniper import load
real = [n["text"] for n in load("train")]
RARE = ["gut stasis", "pale gums", "ibuprofen", "seizure", "rabbit", "laboured breathing"]
def tok(s): return ["<s>"] + re.findall(r"[\w'/.-]+|[,;:]", s.lower()) + ["</s>"]
# [listing: collapse]
def fit(texts):
    m = collections.defaultdict(collections.Counter)
    for t in texts:
        w = tok(t)
        for a, b in zip(w, w[1:]): m[a][b] += 1
    return m

def sample(m, r, top_p=0.9, max_len=60):
    w, out = "<s>", []
    while len(out) < max_len:
        items = m[w].most_common(); tot = sum(c for _, c in items); keep, acc = [], 0
        for x, c in items:                                  # nucleus: keep the most likely words up to p
            keep.append((x, c)); acc += c
            if acc / tot >= top_p: break
        w = r.choices([x for x, _ in keep], [c for _, c in keep])[0]
        if w == "</s>": break
        out.append(w)
    return " ".join(out)
# [/listing]
def stats(texts):
    words = [w for t in texts for w in tok(t)[1:-1]]
    big = {(a, b) for t in texts for a, b in zip(tok(t), tok(t)[1:])}
    per1k = {k: round(1000 * sum(k in t.lower() for t in texts) / len(texts)) for k in ("rabbit", "gut stasis", "pale gums")}
    return len(set(words)), len(big), per1k
print("== inject ==")
curves = {}
for mode in ("replace", "accumulate"):
    r = random.Random(0); data = list(real); latest = list(real); curves[mode] = []
    for g in range(9):
        v, b, rare = stats(latest); curves[mode].append(b)  # what the current generation actually produces
        if g in (0, 1, 2, 4, 8): print(f"{mode:10s} gen {g}: vocabulary {v:4d}  distinct bigrams {b:4d}  per 1,000 notes {rare}")
        m = fit(data); latest = [sample(m, r) for _ in range(len(real))]
        data = latest if mode == "replace" else data + latest
from kiln import plots
f, ax = plots.fig(6, 3.6)
for i, (mode, ys) in enumerate(curves.items()):
    ax.plot(range(9), ys, label=f"train on {'previous generation only' if mode == 'replace' else 'real + all previous'}", **plots.STYLES[i])
ax.set_xlabel("generation"); ax.set_ylabel("distinct word bigrams produced"); ax.legend(frameon=False)
print("figure", plots.save(f, 10, "collapse").name)
