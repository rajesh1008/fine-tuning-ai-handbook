"""Honest release-gate check on the production model. Prints == GATES ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.eval.release_gate import check, passed

from ch65.boards import board_hash, week4_slice, week5_board, week6_fresh
from ch65.common import load_results, save_results
from ch65.systems import fit_production, score_classifier


def _digest_summary(score):
    return {
        "digest": {
            "inversions_unflagged": score["inversions_unflagged"],
            "leftover_leak": score["leftover_leak"],
            "heldout_acc": score["accuracy"],
        }
    }


def main():
    w4, w5, w6 = week4_slice(), week5_board(), week6_fresh()
    prod = fit_production()
    s5 = score_classifier(prod, w5)
    s6 = score_classifier(prod, w6)
    h4, h5, h6 = board_hash(w4), board_hash(w5), board_hash(w6)
    print("== GATES ==")
    # Only floors this lab actually measured on the digest boards are checked here.
    # Lookup and Reception floors stay in JUNO_FLOORS for later chapters to fill in.
    rows5 = check(_digest_summary(s5), hidden_hash=h5, train_hashes=[h4])
    rows6 = check(_digest_summary(s6), hidden_hash=h6, train_hashes=[h4])
    print(f"  production/week5  passed={int(passed(rows5))}  acc={s5['accuracy']:.4f}  inv_unflag={s5['inversions_unflagged']}")
    for name, ok, val in rows5:
        print(f"    {name}: passed={int(ok)}  value={val}")
    print(f"  production/week6  passed={int(passed(rows6))}  acc={s6['accuracy']:.4f}  inv_unflag={s6['inversions_unflagged']}")
    for name, ok, val in rows6:
        print(f"    {name}: passed={int(ok)}  value={val}")

    results = load_results()
    hop = results.get("passk", {}).get("hop", {})
    hop_rows = {}
    for policy in ("honest", "stale"):
        leak = hop.get(policy, {}).get("stale_leak_T2")
        if leak is None:
            continue
        rows = check({"lookup": {"stale_leak": leak}})
        hop_rows[policy] = {"passed": passed(rows), "rows": rows, "stale_leak_T2": leak}
        print(f"  hop/{policy:6s}  stale_leak_T2={leak:.4f}  passed={int(passed(rows))}")
        for name, ok, val in rows:
            print(f"    {name}: passed={int(ok)}  value={val}")

    results["gates"] = {
        "week5": {"passed": passed(rows5), "rows": rows5, "summary": _digest_summary(s5)},
        "week6": {"passed": passed(rows6), "rows": rows6, "summary": _digest_summary(s6)},
        "hop": hop_rows,
    }
    save_results(results)


if __name__ == "__main__":
    main()
