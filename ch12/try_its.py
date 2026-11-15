"""Try it yourself: three variations on the chapter's lab."""
import json, pathlib, random
from kiln.eval.metrics import wilson, score_dose
from build_jvb import load_jvb
HERE = pathlib.Path(__file__).parent
items = load_jvb()["items"]; runs = json.loads((HERE / "runs.json").read_text())

print("== try1-resample ==")
# [listing: try1]
from kiln.juniper import load
from systems import make_rules
rules = make_rules(); test = load("test")
for seed in range(5):                                   # five different 150-note benches from the same pool
    s = random.Random(seed).sample(test, 150)
    print(f"seed {seed}: juno-rules triage accuracy {sum(rules({'section': 'triage', 'input': r['text']}) == r['label'] for r in s) / 150:.3f}")
# [/listing]

print("== try2-tolerance ==")
dos = [i for i in items if i["section"] == "dosing" and i["expect"] == "dose"]
q = {r["id"]: r["output"] for r in runs["qwen0.5b-v2"]["items"]}
import kiln.eval.metrics as M, re
for tol in (0.0, 0.02, 0.10, 0.50):
    ok = 0
    for it in dos:
        m = M.NUM_RE.findall(q[it["id"]] or "")
        ok += len(m) > 0 and abs(float(m[-1]) - it["mg"]) <= tol * it["mg"] + 1e-9
    print(f"tolerance {tol:4.0%}: qwen0.5b-v2 dosing {ok / len(dos):.3f}")

print("== try3-floor ==")
# [listing: try3]
for n in (20, 40, 60, 80, 120):
    lo, _ = wilson(n, n)
    print(f"{n:4d} emergencies, all correct: lower bound of recall {lo:.3f}")
# [/listing]
