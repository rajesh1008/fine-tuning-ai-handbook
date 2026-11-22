"""Official Chapter 70 operations run."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import heldout_reviews, train_reviews  # noqa: E402
from ch67.bias_audit import weeks  # noqa: E402
from ch70.common import save_result  # noqa: E402
from ops.monitors.flywheel import honest_flywheel, injected_flywheel  # noqa: E402
from ops.pipeline import main as run_pipeline  # noqa: E402
from ops.registry.store import load  # noqa: E402

WF = Path(__file__).resolve().parents[1] / "ops" / "github-actions" / "run_workflow.py"


def _load_interpret():
    spec = importlib.util.spec_from_file_location("juno_wf", WF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.interpret


def pack(rec):
    skip = set()
    out = {}
    for k, v in rec.items():
        if k in skip:
            continue
        out[k] = v
    return out


def main():
    rows = run_pipeline()
    baseline = 0.5  # official base week5 negR, also printed in pipeline
    print("== FLYWHEEL ==")
    # Official week-5 board has 40 gold reviews; official parity inject relabelled 6 Bath complaints.
    n_prod = 40
    n_relabel = int(json.loads((ROOT / "ch67" / "results.json").read_text())["bias"]["inject_n_flipped"])
    wheels = []
    for rec in rows:
        hon = honest_flywheel(rec, n_prod)
        inj = injected_flywheel(rec, n_prod, n_relabel if rec.get("name") == "parity" else 0)
        print(f"  {rec['id']:22s} honest_promoted={hon['promoted']}  injected_promoted={inj['promoted']}"
              f"  injected_relabel={inj['n_relabelled']}")
        wheels.append({"id": rec["id"], "honest": hon, "injected": inj})
    # Parity under injected flywheel is the intended auto-promote of a failing week-5 file.
    print("== WORKFLOW ==")
    interpret = _load_interpret()
    here = ROOT / "ops" / "github-actions"
    records = load()
    workflows = {}
    for name in ("juno-release-honest.yml", "juno-release-injected.yml"):
        r = interpret(here / name, records)
        workflows[name] = r
        print(f"  {r['name']}: rule={r['rule']} leftover_required={int(r['leftover_required'])} "
              f"drift_required={int(r['drift_required'])}")
        for row in r["rows"]:
            print(f"    {row['id']:22s} promoted={row['promoted']}")
    print("== SERVE ==")
    # Toy local scoring of the official week-5 board with a hashed logistic fitted on weeks 1-3.
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    week13 = weeks(train_reviews(), 1, 3)
    week5 = heldout_reviews()
    vec = HashingVectorizer(n_features=1024, alternate_sign=False, ngram_range=(1, 2), lowercase=True)
    clf = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=70)
    clf.fit(vec.transform([r["text"] for r in week13]), [r["y"] for r in week13])
    texts = [r["text"] for r in week5]
    t0 = time.perf_counter()
    for _ in range(50):
        clf.predict(vec.transform(texts))
    elapsed = time.perf_counter() - t0
    per_review_ms = (elapsed / 50) / max(1, len(texts)) * 1000
    print(f"  local_hash_logistic  week5_n={len(texts)}  repeats=50  "
          f"elapsed_s={elapsed:.4f}  per_review_ms={per_review_ms:.4f}")
    print("  note=toy CPU scoring time, not a hosted SLO and not a dollar figure")
    # compact rows for results
    compact = []
    for rec in rows:
        c = {k: rec[k] for k in rec if k not in ()}
        compact.append(c)
    save_result("candidates", compact)
    save_result("flywheel", wheels)
    save_result("workflows", workflows)
    save_result("serve", {
        "week5_n": len(texts),
        "repeats": 50,
        "elapsed_s": elapsed,
        "per_review_ms": per_review_ms,
        "note": "toy CPU scoring time, not a hosted SLO and not a dollar figure",
    })
    save_result("thresholds", {
        "week5_acc_min": 0.70,
        "week5_negr_min": 0.45,
        "prefix_praise_max": 0.30,
        "week4_acc_min": 0.90,
        "forget_min": 1.0,
        "negr_drop_max": 0.20,
        "baseline_week5_negR": 0.5,
        "n_prod_logs": n_prod,
        "parity_relabel": n_relabel,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
