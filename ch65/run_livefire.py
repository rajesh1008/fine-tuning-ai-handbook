"""Shadow, canary and hidden-board comparisons. Prints == LIVEFIRE ==."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.eval.stats import mcnemar, n_for_power, paired_diff, power_two_prop, proportion

from ch65.boards import week4_slice, week5_board, week6_fresh
from ch65.common import SEED, load_results, save_results
from ch65.systems import fit_leaked, fit_production, score_classifier


CANARY_N = 8


def _brief(name, s, diff=None, mc=None):
    extra = ""
    if diff:
        lo, hi = diff["ci95"]
        extra += f"  d={diff['mean']:+.4f}  ci=[{lo:+.4f},{hi:+.4f}]  excl0={int(diff['excludes_zero'])}"
    if mc:
        extra += f"  mcnemar_p={mc['p_value']:.4f}  b_only={mc['b_only']}  c_only={mc['c_only']}"
    print(f"  {name:28s} n={s['n']:3d}  acc={s['accuracy']:.4f}  inv_unflag={s['inversions_unflagged']:2d}{extra}")


def main():
    rng = np.random.default_rng(SEED)
    prod_pipe = fit_production()
    w4, w5, w6 = week4_slice(), week5_board(), week6_fresh()
    # A "candidate" that has not leaked the hidden board, but is a fresh fit
    # with a different seed, so shadow traffic can be compared honestly.
    from apps.reviews_sentiment.data import train_reviews
    from apps.reviews_sentiment.model import fit_logreg
    cand_pipe = fit_logreg(train_reviews(), seed=65)

    print("== LIVEFIRE ==")
    canary_idx = rng.choice(len(w5), size=CANARY_N, replace=False)
    canary = [w5[int(i)] for i in sorted(canary_idx.tolist())]
    print(f"canary_n={CANARY_N}  canary_ids={[r['id'] for r in canary]}")

    boards = {"shadow_week4": w4, "canary_n8": canary, "hidden_week5": w5, "fresh_week6": w6}
    out = {"canary_ids": [r["id"] for r in canary], "production": {}, "candidate": {}, "paired": {}}
    for name, board in boards.items():
        sp = score_classifier(prod_pipe, board)
        sc = score_classifier(cand_pipe, board)
        diff = paired_diff(sp["correct"], sc["correct"], seed=SEED)
        mc = mcnemar(sp["correct"], sc["correct"])
        _brief("prod/" + name, sp)
        _brief("cand/" + name, sc, diff, mc)
        out["production"][name] = {k: v for k, v in sp.items() if k not in ("pred", "conf")}
        out["candidate"][name] = {k: v for k, v in sc.items() if k not in ("pred", "conf")}
        out["paired"][name] = {"diff": diff, "mcnemar": mc}

    # Power: detecting a 0.25 drop (1.00 vs 0.75) at the official canary size vs full n.
    p_hi, p_lo = 1.00, 0.75
    pwr_canary = power_two_prop(p_hi, p_lo, CANARY_N)
    pwr_full = power_two_prop(p_hi, p_lo, len(w5))
    n80 = n_for_power(p_hi, p_lo, power=0.80)
    print(f"power  p1={p_hi:.2f} vs p0={p_lo:.2f}  canary_n={CANARY_N}  power={pwr_canary:.4f}  "
          f"week5_n={len(w5)}  power={pwr_full:.4f}  n_for_80pct={n80}")
    out["power"] = {
        "p_base": p_hi, "p_cand": p_lo, "alpha": 0.05,
        "canary_n": CANARY_N, "canary_power": round(pwr_canary, 4),
        "week5_n": len(w5), "week5_power": round(pwr_full, 4),
        "n_for_80pct": n80,
    }

    results = load_results()
    results["livefire"] = out
    save_results(results)


if __name__ == "__main__":
    main()
