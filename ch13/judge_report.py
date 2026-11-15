"""Read ch13/verdicts.json: judge accuracy by pair type, position bias, length bias, rubric effect,
agreement with the Chapter 12 scorer on real answers, and the agreement-matrix figure."""
import json
import numpy as np
from kiln import ROOT
from kiln.eval.metrics import wilson
from kiln.judge.calibrate import confusion, cohen_kappa
from kiln.plots import fig, save
V = json.loads((ROOT / "ch13" / "verdicts.json").read_text())
sel = lambda **k: [v for v in V if all(v[a] == b for a, b in k.items())]
CONFIGS = [c for c in [("qwen0.5b", "generic"), ("qwen0.5b", "juniper"), ("qwen1.5b", "juniper")] if sel(judge=c[0], rubric=c[1])]

print("== accuracy ==")
# [listing: accuracy]
for judge, rubric in CONFIGS:
    row = []
    for kind in ("quality", "length", "para", "pad"):
        vs = sel(judge=judge, rubric=rubric, kind=kind)
        if not vs: continue
        k = sum(v["verdict"] == v["gold"] for v in vs)
        row.append(f"{kind} {k:2d}/{len(vs)}")
    print(f"{judge:8s} {rubric:8s} " + "   ".join(row))
# [/listing]

print("== position ==")
# [listing: position]
for judge, rubric in CONFIGS:
    vs = [v for v in sel(judge=judge, rubric=rubric) if v["kind"] != "real"]
    slot_a = np.mean([(v["p_gx"] > 0.5) + (v["p_xg"] > 0.5) for v in vs]) / 2   # share of "A" picks
    flips = np.mean([(v["p_gx"] > 0.5) == (v["p_xg"] > 0.5) for v in vs])       # same slot both orders
    print(f"{judge:8s} {rubric:8s} picks slot A {slot_a:.1%}   verdict follows the slot on {flips:.1%} of pairs")
# [/listing]

print("== residual ==")
# [listing: residual]
# Average the two orders into one preference for G; the slot effect cancels and what is left is content (or style).
for judge, rubric in CONFIGS:
    row = []
    for kind in ("quality", "length", "para", "pad"):
        vs = sel(judge=judge, rubric=rubric, kind=kind)
        if vs: row.append(f"{kind} {sum((v['p_gx'] + 1 - v['p_xg']) / 2 > 0.5 for v in vs):2d}/{len(vs)}")
    print(f"{judge:8s} {rubric:8s} G preferred: " + "   ".join(row))
# [/listing]

print("== length ==")
for judge, rubric in CONFIGS:
    for kind in ("pad", "length"):
        vs = sel(judge=judge, rubric=rubric, kind=kind)
        if not vs: continue
        longer = sum(v["verdict"] == "X" for v in vs); shorter = sum(v["verdict"] == "G" for v in vs)
        print(f"{judge:8s} {rubric:8s} {kind:6s} longer reply wins {longer:2d}, shorter wins {shorter:2d}, tie {len(vs) - longer - shorter:2d}")

print("== real ==")
R = sel(kind="real")
# [listing: real-truth]
truth = ["v1" if v["s1"] > v["s2"] else "v2" if v["s2"] > v["s1"] else "tie" for v in R]
pred = [v["verdict"] for v in R]
# [/listing]
labs = ["v1", "tie", "v2"]
m = confusion(truth, pred, labs)
print("scorer \\ judge   " + "  ".join(f"{l:>4s}" for l in labs))
for l, r in zip(labs, m): print(f"{l:>14s}   " + "  ".join(f"{x:4d}" for x in r))
dec = [(t, p) for t, p in zip(truth, pred) if t != "tie"]
k = sum(t == p for t, p in dec)
lo, hi = wilson(k, len(dec))
print(f"on the {len(dec)} items where the scorer separates them, judge agrees {k}/{len(dec)} ({lo:.2f}-{hi:.2f})")
print(f"Cohen's kappa judge vs scorer, all {len(R)} items: {cohen_kappa(truth, pred):.2f}")

# figure: agreement matrices, gold versus judge on JRP and regex scorer versus judge on real answers
f, axes = fig(7.2, 3.4); f.clf()
vs = [v for v in sel(judge="qwen0.5b", rubric="juniper") if v["kind"] != "real"]
panels = [(confusion([v["gold"] for v in vs], [v["verdict"] for v in vs], ["G", "tie", "X"]),
           ["good", "tie", "other"], "gold", "JRP pairs, juniper rubric"), (m, labs, "regex scorer", "real v1 vs v2 answers")]
for j, (cm, ticks, ylab, title) in enumerate(panels):
    ax = f.add_subplot(1, 2, j + 1)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1) * 1.1)
    for (rr, c), x in np.ndenumerate(cm):
        ax.text(c, rr, str(x), ha="center", va="center", color="white" if x > 0.6 * cm.max() else "black",
                fontsize=11, weight="bold")
    ax.set_xticks(range(3), ticks); ax.set_yticks(range(3), ticks)
    ax.set_xlabel("judge verdict"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=10)
save(f, 13, "agreement")

print("== scoreboard ==")
from kiln.scoreboard import Scoreboard
sb = Scoreboard()
sb.record(13, "jrp_pairs", len(sel(judge="qwen0.5b", rubric="juniper", kind="quality")) * 4, "pairs", "JRP v1.0, 24 scenarios x 4 pair types")
for judge, rubric in CONFIGS:
    vs = [v for v in sel(judge=judge, rubric=rubric) if v["kind"] in ("quality", "length")]
    acc = float(np.mean([v["verdict"] == "G" for v in vs]))
    slot = float(np.mean([(v["p_gx"] > 0.5) == (v["p_xg"] > 0.5) for v in vs]))
    sb.record(13, f"judge_{judge}_{rubric}_quality_length_acc", round(acc, 3), "fraction", "both orders, 48 pairs with a better reply")
    sb.record(13, f"judge_{judge}_{rubric}_slot_following", round(slot, 3), "fraction", "verdict decided by position")
    print(f"{judge} {rubric}: accuracy on quality+length {acc:.3f}, slot-following {slot:.3f}")
sb.record(13, "judge_vs_regex_kappa_real", round(cohen_kappa(truth, pred), 2), "", "qwen0.5b judge, v1 vs v2, 36 JVB items")
