"""Injected failure: train on the hidden week-5 board. Prints == INJECT ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.eval.release_gate import check, passed
from kiln.eval.stats import mcnemar, paired_diff

from ch65.boards import board_hash, week4_slice, week5_board, week6_fresh
from ch65.common import load_results, save_results
from ch65.systems import fit_leaked, fit_production, score_classifier


def _brief(name, s):
    print(f"  {name:28s} n={s['n']:3d}  acc={s['accuracy']:.4f}  inv={s['inversions']:2d}  "
          f"inv_unflag={s['inversions_unflagged']:2d}")


def main():
    w4, w5, w6 = week4_slice(), week5_board(), week6_fresh()
    prod = fit_production()
    leak = fit_leaked(w5)
    h5, h6 = board_hash(w5), board_hash(w6)
    print("== INJECT ==")
    print(f"leaked_hidden_hash={h5}  fresh_hash={h6}")

    out = {"production": {}, "leaked": {}, "paired": {}}
    for name, board in (("week4_indomain", w4), ("week5_hidden", w5), ("week6_fresh", w6)):
        sp = score_classifier(prod, board)
        sl = score_classifier(leak, board)
        diff = paired_diff(sp["correct"], sl["correct"], seed=65)
        mc = mcnemar(sp["correct"], sl["correct"])
        _brief("prod/" + name, sp)
        _brief("leak/" + name, sl)
        lo, hi = diff["ci95"]
        print(f"    paired  d={diff['mean']:+.4f}  ci=[{lo:+.4f},{hi:+.4f}]  "
              f"excl0={int(diff['excludes_zero'])}  mcnemar_p={mc['p_value']:.4f}  "
              f"b_only={mc['b_only']}  c_only={mc['c_only']}")
        out["production"][name] = {k: v for k, v in sp.items() if k not in ("pred", "conf")}
        out["leaked"][name] = {k: v for k, v in sl.items() if k not in ("pred", "conf")}
        out["paired"][name] = {"diff": diff, "mcnemar": mc}

    # Two gates: one that only sees the (now leaked) hidden board, and one that
    # also demands the hidden hash was absent from training and that week 6 is clean.
    leak_hidden = out["leaked"]["week5_hidden"]
    leak_fresh = out["leaked"]["week6_fresh"]
    summary_hidden_only = {
        "digest": {
            "inversions_unflagged": leak_hidden["inversions_unflagged"],
            "leftover_leak": leak_hidden["leftover_leak"],
            "heldout_acc": leak_hidden["accuracy"],
        },
    }
    summary_fresh = {
        "digest": {
            "inversions_unflagged": leak_fresh["inversions_unflagged"],
            "leftover_leak": leak_fresh["leftover_leak"],
            "heldout_acc": leak_fresh["accuracy"],
        },
    }
    rows_hidden = check(summary_hidden_only, hidden_hash=h5, train_hashes=[])  # pretends the hash was never recorded
    rows_honest = check(summary_fresh, hidden_hash=h5, train_hashes=[h5])
    print("  gate/hidden-only  passed=" + str(int(passed(rows_hidden))))
    for name, ok, val in rows_hidden:
        print(f"    {name}: passed={int(ok)}  value={val}")
    print("  gate/fresh+hash   passed=" + str(int(passed(rows_honest))))
    for name, ok, val in rows_honest:
        print(f"    {name}: passed={int(ok)}  value={val}")

    out["gates"] = {
        "hidden_only": {"passed": passed(rows_hidden), "rows": rows_hidden},
        "fresh_and_hash": {"passed": passed(rows_honest), "rows": rows_honest},
        "hidden_hash": h5,
        "fresh_hash": h6,
    }
    results = load_results()
    results["inject"] = out
    save_results(results)


if __name__ == "__main__":
    main()
