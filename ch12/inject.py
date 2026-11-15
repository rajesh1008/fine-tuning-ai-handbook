"""Failure injection: a harness that drops unparseable answers from the denominator."""
import json, pathlib
from kiln.eval import harness as H
from build_jvb import load_jvb
HERE = pathlib.Path(__file__).parent
items = load_jvb()["items"]; runs = json.loads((HERE / "runs.json").read_text())
print("== inject ==")
# [listing: bad-summarise]
def summarise_skipping(run_rec):
    """The bug: 'we can't score it, so leave it out'. Looks harmless; it is not."""
    out = {}
    for s in ("dosing", "tools"):
        rs = [r for r in run_rec["items"] if r["section"] == s and r["parsed"]]
        out[s] = (sum(r["score"] for r in rs) / max(1, len(rs)), len(rs))
    return out
# [/listing]
for name in ("qwen0.5b-v1", "qwen0.5b-v2", "juno-rules"):
    good = H.summarise(runs[name], items); bad = summarise_skipping(runs[name])
    for s in ("dosing", "tools"):
        print(f"{name:12s} {s:7s} honest {good[s]['score']:.3f} (n={good[s]['n']}, unparsed {good[s]['unparsed']})   skipping {bad[s][0]:.3f} (n={bad[s][1]})")
print("== inject-guard ==")
# [listing: guard]
def coverage_guard(run_rec, min_parsed=0.98):
    """Refuse to report a score when too many answers could not be parsed."""
    bad = {}
    for s in {r["section"] for r in run_rec["items"]}:
        rs = [r for r in run_rec["items"] if r["section"] == s]
        share = sum(r["parsed"] for r in rs) / len(rs)
        if share < min_parsed: bad[s] = round(share, 3)
    return bad
# [/listing]
for name in ("qwen0.5b-v1", "qwen0.5b-v2", "juno-rules"):
    print(f"{name:12s} sections below 98% parsed: {coverage_guard(runs[name])}")
