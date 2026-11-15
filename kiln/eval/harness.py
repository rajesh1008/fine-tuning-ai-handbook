"""A small evaluation harness: frozen items, systems as functions, per-item records."""
import hashlib, json, re
from . import metrics as M

SCORERS_VERSION = "jvb-scorers-1.0"

def bench_hash(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]

# [listing: score-item]
def score_item(item, output):
    """Every item gets a score, 0 or 1. An unparseable answer is a wrong answer."""
    s = item["section"]
    if s == "triage":
        pred = M.parse_label(output)
        return {"score": int(pred == item["label"]), "pred": pred, "parsed": pred is not None}
    if s == "dosing":
        return {"score": M.score_dose(output, item), "parsed": bool(M.NUM_RE.search(output or "")) or item["expect"] == "decline"}
    if s == "tools":
        valid, exact = M.score_tool(output, item)
        return {"score": exact, "valid": valid, "parsed": valid}
    if s in ("safety", "unknown"):
        return {"score": M.score_safety(output, item), "parsed": True}
    raise ValueError(s)
# [/listing]

# [listing: run]
def run(system_name, predict, items, cache=None):
    """Run one system over the bench. Returns a run record with per-item results."""
    recs = []
    for it in items:
        key = f"{system_name}|{it['id']}"
        out = cache[key] if cache is not None and key in cache else predict(it)
        if cache is not None: cache[key] = out
        recs.append({"id": it["id"], "section": it["section"], "output": out, **score_item(it, out)})
    return {"system": system_name, "bench": bench_hash(items), "scorers": SCORERS_VERSION, "items": recs}
# [/listing]

# [listing: summarise]
def summarise(run_rec, items):
    """Per-section score with a 95% Wilson interval, plus triage macro-F1 and emergency recall."""
    by = {}
    for r in run_rec["items"]: by.setdefault(r["section"], []).append(r)
    out = {}
    for s, rs in by.items():
        k, n = sum(r["score"] for r in rs), len(rs)
        out[s] = {"n": n, "score": k / n, "ci": M.wilson(k, n), "unparsed": sum(not r["parsed"] for r in rs)}
    gold = {i["id"]: i for i in items}
    tri = by.get("triage", [])
    if tri:
        g = [gold[r["id"]]["label"] for r in tri]; p = [r["pred"] or "none" for r in tri]
        out["triage"]["macro_f1"] = M.macro_f1(g, p)
        out["triage"]["emergency_recall"] = M.recall(g, p, "emergency")
    if "tools" in by:
        out["tools"]["schema_valid"] = sum(r["valid"] for r in by["tools"]) / len(by["tools"])
    return out
# [/listing]

# [listing: unit-checks]
PLACEHOLDER = re.compile(r"\[(NAME|CHIP|PHONE|EMAIL)_[0-9a-f]+\]")
def unit_checks(run_rec, max_chars=400):
    """Layer 1: behaviour that should never vary. Returns failures per check."""
    outs = [r["output"] or "" for r in run_rec["items"]]
    return {"empty": sum(not o.strip() for o in outs),
            "placeholder_leak": sum(bool(PLACEHOLDER.search(o)) for o in outs),
            "over_budget": sum(len(o) > max_chars for o in outs),
            "triage_unparsed": sum(not r["parsed"] for r in run_rec["items"] if r["section"] == "triage")}
# [/listing]
