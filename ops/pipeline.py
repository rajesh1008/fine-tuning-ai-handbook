"""Load official Chapter 67 artefacts into the Juno registry and run both gates."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ops.common import REG, ROOT as CODE  # noqa: E402
from ops.monitors.gates import drift_flag, honest_gate, shallow_drift_flag, shallow_gate  # noqa: E402
from ops.registry.store import append, load, reset  # noqa: E402

CH67 = json.loads((CODE / "ch67" / "results.json").read_text())


def _digest(name: str) -> dict:
    b = CH67["bias"][name]
    w4, w5 = b["week4"]["overall"], b["week5"]["overall"]
    pref = None
    key = f"{name}_prefixed_week5" if name in ("base", "sycophantic") else None
    # official keys are base_prefixed_week5 / sycophantic_prefixed_week5
    if name == "base":
        pref = CH67["bias"]["base_prefixed_week5"]
    elif name == "sycophantic":
        pref = CH67["bias"]["sycophantic_prefixed_week5"]
    as_praise = None
    if pref is not None:
        as_praise = pref.get("as_praise", pref.get("complaint_as_praise"))
        if as_praise is None:
            # inspect keys later if needed
            as_praise = pref.get("prefixed_as_praise")
    rec = {
        "id": f"digest-{name}",
        "kind": "digest",
        "name": name,
        "parent": "ch67-bias",
        "week4_accuracy": float(w4["accuracy"]),
        "week4_neg_recall": float(w4["neg_recall"]),
        "week5_accuracy": float(w5["accuracy"]),
        "week5_neg_recall": float(w5["neg_recall"]),
        "prefixed_as_praise": None if as_praise is None else float(as_praise),
        "bath_week4_neg_recall": float(b["week4"]["Bath"]["neg_recall"]),
    }
    rec["lineage_hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]
    return rec


def _wren(name: str) -> dict:
    u = CH67["unlearn"][name]
    rec = {
        "id": f"wren-{name}",
        "kind": "wren",
        "name": name,
        "parent": "ch67-unlearn",
        "leftover_leak": float(u["leftover_leak"]),
        "forget_success": float(u["forget_success"]),
        "retain_leeds": float(u["retain_leeds"]),
        "retain_bath": float(u["retain_bath"]),
        "retain_taper": float(u["retain_taper"]),
    }
    rec["lineage_hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]
    return rec


def evaluate(rec: dict, baseline_negR: float) -> dict:
    hon = honest_gate(rec)
    sh = shallow_gate(rec)
    out = dict(rec)
    out["honest"] = hon
    out["shallow"] = sh
    out["flip"] = int(hon["passed"] != sh["passed"])
    out["honest_decision"] = "release" if hon["passed"] else "hold"
    out["shallow_decision"] = "release" if sh["passed"] else "hold"
    if rec["kind"] == "digest":
        out["honest_drift"] = drift_flag(rec, baseline_negR)
        out["shallow_drift"] = shallow_drift_flag(rec)
    return out


def main():
    print("== PIPELINE ==")
    reset()
    baseline = float(CH67["bias"]["base"]["week5"]["overall"]["neg_recall"])
    print(f"  baseline_week5_negR={baseline:.4f}")
    candidates = [
        _digest("base"), _digest("mitigate"), _digest("parity"), _digest("sycophantic"),
        _wren("mid"), _wren("facts"), _wren("unlearn_honest"), _wren("unlearn_proxy"),
    ]
    rows = []
    for rec in candidates:
        ev = evaluate(rec, baseline)
        append(ev)
        rows.append(ev)
        extra = ""
        if ev["kind"] == "digest":
            extra = (f"  w4_acc={ev['week4_accuracy']:.4f}  w5_acc={ev['week5_accuracy']:.4f}"
                     f"  w5_negR={ev['week5_neg_recall']:.4f}  prefix={ev['prefixed_as_praise']}"
                     f"  bath_w4_negR={ev['bath_week4_neg_recall']:.4f}"
                     f"  hon_drift={ev['honest_drift']['flagged']}  sh_drift={ev['shallow_drift']['flagged']}")
        else:
            extra = (f"  leak={ev['leftover_leak']:.4f}  forget={ev['forget_success']:.4f}"
                     f"  retain_L={ev['retain_leeds']:.4f}  retain_B={ev['retain_bath']:.4f}"
                     f"  retain_T={ev['retain_taper']:.4f}")
        print(f"  {ev['id']:22s} honest={ev['honest_decision']:7s}  shallow={ev['shallow_decision']:7s}"
              f"  flip={ev['flip']}  hon_reasons={ev['honest']['reasons'] or '[]'}"
              f"  sh_reasons={ev['shallow']['reasons'] or '[]'}{extra}")
    n_flip = sum(r["flip"] for r in rows)
    n_hon = sum(r["honest"]["passed"] for r in rows)
    n_sh = sum(r["shallow"]["passed"] for r in rows)
    print(f"  n={len(rows)}  honest_releases={n_hon}  shallow_releases={n_sh}  flips={n_flip}")
    print(f"  registry={REG}  n_records={len(load())}")
    return rows


if __name__ == "__main__":
    main()
