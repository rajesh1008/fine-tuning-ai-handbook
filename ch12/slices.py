"""Slice the JVB results: per-species scores, small-slice warnings and an aggregate that hides a regression."""
import json, pathlib
from kiln.eval.metrics import wilson
from build_jvb import load_jvb
HERE = pathlib.Path(__file__).parent
items = {i["id"]: i for i in load_jvb()["items"]}
runs = json.loads((HERE / "runs.json").read_text())

print("== slices ==")
# [listing: slices]
def slice_scores(run, key, min_n=20):
    """Score per value of an item field, with an interval and a flag on slices too small to read."""
    by = {}
    for r in run["items"]:
        by.setdefault((r["section"], items[r["id"]].get(key, "-")), []).append(r["score"])
    for (sec, v), xs in sorted(by.items()):
        lo, hi = wilson(sum(xs), len(xs))
        flag = "  (too few to read)" if len(xs) < min_n else ""
        yield f"{sec:8s} {v:7s} n={len(xs):3d}  {sum(xs) / len(xs):.3f} [{lo:.3f},{hi:.3f}]{flag}"
# [/listing]
for name in ("juno-rules", "qwen0.5b-v2"):
    print(f"-- {name}")
    for line in slice_scores(runs[name], "species"):
        if line.startswith(("triage", "dosing")): print(line)

print("== simpson ==")
# [listing: simpson]
def by_section(run):
    out = {}
    for r in run["items"]: out.setdefault(r["section"], []).append(r["score"])
    return {s: (sum(x), len(x)) for s, x in out.items()}
a, b = by_section(runs["qwen0.5b-v1"]), by_section(runs["qwen0.5b-v2"])
tot = lambda d: sum(k for k, n in d.values()) / sum(n for k, n in d.values())
print(f"pooled over 272 items: v1 {tot(a):.3f}  v2 {tot(b):.3f}")
for s in a:
    print(f"  {s:8s} v1 {a[s][0]:3d}/{a[s][1]:<3d}  v2 {b[s][0]:3d}/{b[s][1]:<3d}  change {b[s][0] - a[s][0]:+d}")
# [/listing]
