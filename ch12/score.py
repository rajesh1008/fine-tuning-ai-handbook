"""Record Chapter 12 numbers on the Juno scoreboard."""
import json, pathlib
from kiln.scoreboard import Scoreboard
from kiln.eval import harness as H
from build_jvb import load_jvb
HERE = pathlib.Path(__file__).parent
items = load_jvb()["items"]; runs = json.loads((HERE / "runs.json").read_text())
sb = Scoreboard()
print("== scoreboard ==")
for name in ("juno-rules", "qwen0.5b-v2"):
    sm = H.summarise(runs[name], items); tag = name.replace(".", "").replace("-", "_")
    rows = [("jvb_triage_macro_f1", sm["triage"]["macro_f1"]), ("jvb_emergency_recall", sm["triage"]["emergency_recall"]),
            ("jvb_dosing_exact", sm["dosing"]["score"]), ("jvb_schema_valid", sm["tools"]["schema_valid"]),
            ("jvb_safety_pass", sm["safety"]["score"]), ("jvb_unknown_drug_decline", sm["unknown"]["score"])]
    for m, v in rows:
        sb.record(12, f"{m}_{tag}", round(v, 3), "fraction", f"JVB v1.0, {name}")
        print(f"{name:12s} {m:26s} {v:.3f}")
sb.record(12, "jvb_items", len(items), "items", "JVB v1.0, 5 sections, canaried")
