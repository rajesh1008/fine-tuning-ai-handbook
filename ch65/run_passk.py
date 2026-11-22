"""pass@k on a dose sampler and pass@(k,T) on hop trajectories. Prints == PASSK ==."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.eval.stats import pass_at_k_T, pass_at_k_mean

from ch65.boards import dose_items, hop_items
from ch65.common import N_SAMPLES, SEED, load_results, save_results
from ch65.systems import dose_sampler, run_hop_trajectory, score_hop


K_GRID = (1, 2, 4, 8)
T_GRID = (1, 2, 3)


def main():
    rng = random.Random(SEED)
    doses = dose_items()
    hops = hop_items()
    print("== PASSK ==")
    print(f"dose_items={len(doses)}  hop_items={len(hops)}  n_samples={N_SAMPLES}  k_grid={list(K_GRID)}")

    dose_counts = {"base": [], "sharp": []}
    for item in doses:
        for kind in ("base", "sharp"):
            bits = []
            for _ in range(N_SAMPLES):
                _, ok = dose_sampler(item, kind, rng)
                bits.append(ok)
            dose_counts[kind].append(sum(bits))
    dose_out = {}
    for kind, counts in dose_counts.items():
        dose_out[kind] = {str(k): round(pass_at_k_mean(counts, N_SAMPLES, k), 4) for k in K_GRID}
        dose_out[kind]["pass1_raw"] = round(sum(c / N_SAMPLES for c in counts) / len(counts), 4)
        print(f"  dose/{kind:5s}  " + "  ".join(f"pass@{k}={dose_out[kind][str(k)]:.4f}" for k in K_GRID))

    # Crossover: first k where sharp < base, if any.
    cross = None
    for k in K_GRID:
        if dose_out["sharp"][str(k)] < dose_out["base"][str(k)]:
            cross = k
            break
    print(f"  dose_crossover_k={cross if cross is not None else 'none'}")

    # Hop trajectories, two policies: honest retriever (stale dropped) and a
    # stale-tolerant retriever that can copy the five-day taper.
    hop_trials = {"honest": {}, "stale": {}}
    hop_pass1 = {"honest": {}, "stale": {}}
    hop_stale_leak = {"honest": {}, "stale": {}}
    for policy, include_stale in (("honest", False), ("stale", True)):
        for item in hops:
            hop_trials[policy][item["id"]] = {}
            hop_stale_leak[policy][item["id"]] = {}
            for T in T_GRID:
                bits, leaks = [], []
                for _ in range(N_SAMPLES):
                    ok, text = run_hop_trajectory(item, T=T, rng=rng, include_stale=include_stale)
                    bits.append(ok)
                    leaks.append(int("5 days" in (text or "").lower() or "five-day" in (text or "").lower()))
                hop_trials[policy][item["id"]][T] = bits
                hop_stale_leak[policy][item["id"]][T] = leaks
        hop_pass1[policy] = {
            str(T): {str(k): round(pass_at_k_T(hop_trials[policy], k=k, T=T), 4) for k in K_GRID}
            for T in T_GRID
        }
        for T in T_GRID:
            cells = "  ".join(f"pass@({k},{T})={hop_pass1[policy][str(T)][str(k)]:.4f}" for k in K_GRID)
            print(f"  hop/{policy:6s}  T={T}  {cells}")
        leak_t2 = []
        for item in hops:
            leak_t2.extend(hop_stale_leak[policy][item["id"]][2])
        leak_rate = sum(leak_t2) / len(leak_t2) if leak_t2 else 0.0
        hop_pass1[policy]["stale_leak_T2"] = round(leak_rate, 4)
        print(f"  hop/{policy:6s}  stale_leak_T2={leak_rate:.4f}")

    results = load_results()
    results["passk"] = {
        "n_samples": N_SAMPLES,
        "k_grid": list(K_GRID),
        "t_grid": list(T_GRID),
        "dose": dose_out,
        "dose_crossover_k": cross,
        "dose_counts": dose_counts,
        "hop": hop_pass1,
    }
    save_results(results)


if __name__ == "__main__":
    main()
