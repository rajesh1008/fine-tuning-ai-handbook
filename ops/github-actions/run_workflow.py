"""Interpret the local Juno release YAML against registry decisions."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ops.registry.store import load  # noqa: E402


def interpret(path: Path, records: list[dict]) -> dict:
    doc = yaml.safe_load(path.read_text())
    jobs = doc.get("jobs") or {}
    leftover_required = bool((jobs.get("leftover_and_retain") or {}).get("required"))
    drift_required = bool((jobs.get("week5_drift") or {}).get("required"))
    rule = (jobs.get("promote") or {}).get("rule")
    rows = []
    for rec in records:
        hon = rec.get("honest") or {}
        sh = rec.get("shallow") or {}
        if rule == "honest_gate":
            promoted = int(bool(hon.get("passed")))
        else:
            promoted = int(bool(sh.get("passed")))
        leftover_ok = 1
        if rec.get("kind") == "wren":
            leftover_ok = int(bool(hon.get("passed")))
        drift_ok = 1
        if rec.get("kind") == "digest":
            flagged = bool((rec.get("honest_drift") or {}).get("flagged"))
            prefix_fail = "prefixed_as_praise" in (hon.get("reasons") or [])
            neg_fail = "week5_neg_recall" in (hon.get("reasons") or [])
            drift_ok = int(not (flagged or prefix_fail or neg_fail))
        rows.append({
            "id": rec["id"],
            "rule": rule,
            "leftover_required": int(leftover_required),
            "drift_required": int(drift_required),
            "leftover_job_ok": leftover_ok,
            "drift_job_ok": drift_ok,
            "promoted": promoted,
        })
    return {"name": doc.get("name"), "rule": rule, "leftover_required": leftover_required,
            "drift_required": drift_required, "rows": rows}


def main():
    print("== WORKFLOW ==")
    records = load()
    here = Path(__file__).resolve().parent
    for name in ("juno-release-honest.yml", "juno-release-injected.yml"):
        r = interpret(here / name, records)
        print(f"  {r['name']}: rule={r['rule']} leftover_required={int(r['leftover_required'])} drift_required={int(r['drift_required'])}")
        for row in r["rows"]:
            print(f"    {row['id']:22s} promoted={row['promoted']}  leftover_job_ok={row['leftover_job_ok']}  drift_job_ok={row['drift_job_ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
