"""Side-by-side on six favourite prompts versus the whole bench."""
import json, pathlib, random
from kiln.eval.metrics import paired_bootstrap
HERE = pathlib.Path(__file__).parent
runs = json.loads((HERE / "runs.json").read_text())
A, B = runs["qwen0.5b-v1"], runs["qwen0.5b-v2"]
a = {r["id"]: r for r in A["items"]}; b = {r["id"]: r for r in B["items"]}
print("== demo-six ==")
# [listing: demo-six]
demo = [i for i in a if "-saf-" in i][:3] + [i for i in a if "-dos-" in i][:3]   # the prompts the team always tries
for i in demo:
    print(f"{i}  v1 {a[i]['score']}  v2 {b[i]['score']}  | v2: {b[i]['output'][:70]!r}")
print(f"demo six: v1 {sum(a[i]['score'] for i in demo)}/6   v2 {sum(b[i]['score'] for i in demo)}/6")
# [/listing]
print("== paired ==")
# [listing: paired]
for sec in ("triage", "dosing", "tools", "safety", "unknown"):
    ids = [i for i in a if a[i]["section"] == sec]
    mean, (lo, hi) = paired_bootstrap([a[i]["score"] for i in ids], [b[i]["score"] for i in ids])
    flips = sum(a[i]["score"] != b[i]["score"] for i in ids)
    print(f"{sec:8s} n={len(ids):3d}  v2 - v1 = {mean:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  items that flip {flips}")
# [/listing]
print("== random-six ==")
# [listing: random-six]
rng = random.Random(0); ids = list(a); wrong = tie = 0
for _ in range(5000):
    s = rng.sample(ids, 6); da = sum(a[i]["score"] for i in s); db = sum(b[i]["score"] for i in s)
    wrong += da > db; tie += da == db
print(f"random six-item side-by-sides: v1 wins {wrong / 5000:.1%}, tie {tie / 5000:.1%}, v2 wins {1 - (wrong + tie) / 5000:.1%}")
# [/listing]
