"""In-domain week 4 versus held-out week 5 versus a fresh week 6. Prints == VALIDATE ==."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch65.boards import board_hash, week4_slice, week5_board, week6_fresh
from ch65.common import load_results, save_results
from ch65.systems import fit_production, score_classifier


def _row(name, s):
    print(f"  {name:22s} n={s['n']:3d}  acc={s['accuracy']:.4f}  f1={s['macro_f1']:.4f}  "
          f"negR={s['neg_recall']:.4f}  inv={s['inversions']:2d}  "
          f"inv_unflag={s['inversions_unflagged']:2d}")


def main():
    prod = fit_production()
    w4, w5, w6 = week4_slice(), week5_board(), week6_fresh()
    print("== VALIDATE ==")
    print(f"hashes  week4={board_hash(w4)}  week5={board_hash(w5)}  week6={board_hash(w6)}")
    scores = {}
    for name, board in (("week4_indomain", w4), ("week5_heldout", w5), ("week6_fresh", w6)):
        s = score_classifier(prod, board)
        scores[name] = s
        _row("prod/" + name, s)
    results = load_results()
    results["validate"] = {
        "hashes": {"week4": board_hash(w4), "week5": board_hash(w5), "week6": board_hash(w6)},
        "production": {k: {kk: vv for kk, vv in s.items() if kk not in ("pred", "conf")}
                       for k, s in scores.items()},
        # Keep item-level 0/1 for paired tests in later scripts.
        "correct": {k: scores[k]["correct"] for k in scores},
    }
    save_results(results)


if __name__ == "__main__":
    main()
