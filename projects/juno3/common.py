"""Shared paths and scoreboard lookup for the Juno 3 release gate."""
import json
from pathlib import Path

from kiln import ROOT

CH = 73
PROJ = ROOT / "projects" / "juno3"
RES = PROJ / "results.json"
BRIEF = json.loads((PROJ / "brief.json").read_text())
SCORE = json.loads((ROOT / "scoreboard.json").read_text())
WREN_PARAMS = 771_200


def index():
    return {(r["chapter"], r["metric"]): r["value"] for r in SCORE}


def get(chapter, metric, table=None):
    table = SCORE if table is None else table
    for r in table:
        if r["chapter"] == chapter and r["metric"] == metric:
            return r["value"]
    raise KeyError(f"missing scoreboard row ch{chapter} {metric}")


def meets(value, op, threshold):
    if op == ">=":
        return float(value) >= float(threshold)
    if op == "<=":
        return float(value) <= float(threshold)
    if op == "==":
        return float(value) == float(threshold)
    raise ValueError(op)


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def save_results(pack):
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(pack, indent=2, default=str))
