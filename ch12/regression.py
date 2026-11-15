"""Gate the candidate (v2 prompt) against the baseline (v1) and list what broke."""
import json, pathlib, collections
from kiln.eval import harness as H, gates as G
from build_jvb import load_jvb
HERE = pathlib.Path(__file__).parent
items = load_jvb()["items"]; runs = json.loads((HERE / "runs.json").read_text())
print("== gate ==")
# [listing: gate-run]
for cand, base in [("qwen0.5b-v2", "qwen0.5b-v1"), ("juno-rules", None)]:
    sm = H.summarise(runs[cand], items)
    res = G.check(runs[cand], sm, runs[base] if base else None)
    print(f"-- {cand}" + (f" vs {base}" if base else ""))
    for name, ok, v in res:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  value {v:.3f}" if v is not None and name.startswith("floor") else ""))
    print(f"  release: {'GO' if all(ok for _, ok, _ in res) else 'NO-GO'}")
# [/listing]
print("== diff ==")
# [listing: diff-run]
broke, fixed = G.regressions(runs["qwen0.5b-v1"], runs["qwen0.5b-v2"])
print("broke by section:", dict(collections.Counter(r["section"] for r in broke)))
print("fixed by section:", dict(collections.Counter(r["section"] for r in fixed)))
gold = {i["id"]: i for i in items}
for r in [x for x in broke if x["section"] != "triage"][:3]:
    print(f"  {r['id']}: {gold[r['id']]['input'][:60]!r} -> {r['output'][:70]!r}")
# [/listing]
