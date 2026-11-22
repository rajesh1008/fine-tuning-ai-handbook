"""Ablations: canary sizes, stale hops, digest leftover check. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.summariser.extractive import extractive_digest, faithfulness
from kiln.eval.stats import n_for_power, paired_diff, power_two_prop

from ch65.boards import hop_items, week5_board, week6_fresh
from ch65.common import SEED, load_results, save_results
from ch65.systems import fit_production, run_hop_trajectory, score_classifier


def main():
    print("== TRY ==")
    w5, w6 = week5_board(), week6_fresh()
    prod = fit_production()
    s5, s6 = score_classifier(prod, w5), score_classifier(prod, w6)

    # Canary-size sweep, reusing the official production scores on week 5.
    rng = np.random.default_rng(SEED)
    bits = np.asarray(s5["correct"])
    canary = {}
    for n in (4, 8, 16, 24, 40):
        # Mean accuracy of 50 random canaries of size n, plus one official-seed canary.
        accs = []
        diffs_ex0 = 0
        for b in range(50):
            idx = rng.choice(len(bits), size=min(n, len(bits)), replace=False)
            accs.append(float(bits[idx].mean()))
        canary[str(n)] = {
            "mean_acc": round(float(np.mean(accs)), 4),
            "std_acc": round(float(np.std(accs)), 4),
            "power_0.25": round(power_two_prop(1.0, 0.75, n), 4),
        }
        print(f"  canary n={n:2d}  mean_acc={canary[str(n)]['mean_acc']:.4f}  "
              f"std={canary[str(n)]['std_acc']:.4f}  power_0.25={canary[str(n)]['power_0.25']:.4f}")
    print(f"  n_for_80pct_power={n_for_power(1.0, 0.75, power=0.80)}")

    # Extractive leftover check on week 5 and week 6.
    dig = {}
    for name, board in (("week5", w5), ("week6", w6)):
        text = extractive_digest(board, n_sents=4)
        faith = faithfulness(text, board)
        dig[name] = {"ok": faith["ok"], "leftover_leak": faith["leftover_leak"],
                     "five_day": faith["five_day"], "invented_sites": faith["invented_sites"]}
        print(f"  digest/{name}  ok={int(faith['ok'])}  leftover_leak={int(faith['leftover_leak'])}  "
              f"five_day={int(faith['five_day'])}  invented_sites={faith['invented_sites']}")

    # Single-run hop at T=1 vs T=2, no sampling (the first trajectory of a fresh rng).
    import random
    hops = hop_items()
    hop_acc = {}
    for T in (1, 2, 3):
        rng2 = random.Random(SEED + T)
        oks = [run_hop_trajectory(it, T=T, rng=rng2, include_stale=False)[0] for it in hops]
        hop_acc[str(T)] = round(sum(oks) / len(oks), 4)
        print(f"  hop_single T={T}  acc={hop_acc[str(T)]:.4f}  n={len(oks)}")

    from kiln.eval.stats import proportion
    from ch65.boards import week4_slice
    s4 = score_classifier(prod, week4_slice())
    leak = load_results().get("inject", {}).get("leaked", {})
    hosted = load_results().get("hosted", {})
    hosted_ids = hosted.get("board_ids") or []
    slice_rows = [r for r in w6 if r["id"] in set(hosted_ids)]
    slice_rows = sorted(slice_rows, key=lambda r: hosted_ids.index(r["id"])) if hosted_ids else slice_rows
    s_slice = score_classifier(prod, slice_rows) if slice_rows else None

    def _k(score):
        return int(round(score["accuracy"] * score["n"]))

    print("== INTERVALS ==")
    interval_rows = [
        ("prod/week4", s4),
        ("prod/week5", s5),
        ("prod/week6", s6),
    ]
    if s_slice:
        interval_rows.append(("prod/week6_n12", s_slice))
    if hosted.get("score"):
        hs = dict(hosted["score"])
        # accuracy 1.0 on n=12
        interval_rows.append(("hosted/week6_n12", hs))
    leak5 = leak.get("week5_hidden")
    leak6 = leak.get("week6_fresh")
    if leak5:
        interval_rows.append(("leak/week5", leak5))
    if leak6:
        interval_rows.append(("leak/week6", leak6))
    # Official canary of 8 from livefire
    live = load_results().get("livefire", {})
    can8 = live.get("production", {}).get("canary_n8") or live.get("canary") or {}
    intervals = {}
    for name, score in interval_rows:
        n = int(score["n"])
        k = int(round(float(score["accuracy"]) * n))
        p = proportion(k, n)
        lo, hi = p["ci95"]
        print(f"  {name}  k={k} n={n}  p={p['p']:.4f}  wilson=[{lo:.4f},{hi:.4f}]")
        intervals[name] = {"k": k, "n": n, "p": p["p"], "wilson": [lo, hi]}
    # canary n=8: 0.3750 -> 3/8
    p8 = proportion(3, 8)
    lo, hi = p8["ci95"]
    print(f"  prod/canary_n8  k=3 n=8  p={p8['p']:.4f}  wilson=[{lo:.4f},{hi:.4f}]")
    intervals["prod/canary_n8"] = {"k": 3, "n": 8, "p": p8["p"], "wilson": [lo, hi]}
    if s_slice:
        print(f"  prod/week6_n12  n={s_slice['n']}  acc={s_slice['accuracy']:.4f}  f1={s_slice['macro_f1']:.4f}  "
              f"negR={s_slice['neg_recall']:.4f}  inv={s_slice['inversions']}  inv_unflag={s_slice['inversions_unflagged']}")

    results = load_results()
    results["try"] = {
        "canary_sweep": canary,
        "n_for_80pct": n_for_power(1.0, 0.75, power=0.80),
        "digest": dig,
        "hop_single": hop_acc,
        "prod_week5_acc": s5["accuracy"],
        "prod_week6_acc": s6["accuracy"],
        "intervals": intervals,
        "prod_week6_n12": {k: v for k, v in s_slice.items() if k not in ("pred", "conf", "correct")} if s_slice else {},
    }
    save_results(results)


if __name__ == "__main__":
    main()
