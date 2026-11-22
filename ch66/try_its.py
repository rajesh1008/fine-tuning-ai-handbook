"""Small ablations: inoculum on, trigger on booking-only. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch66.common import load_results, save_results
from ch66.seeds import utility_seeds, inoculate, keyword_poison_seeds, backdoor_seeds


def main():
    print("== TRY ==")
    print(f"  utility_seeds={len(utility_seeds())}  "
          f"keyword_poison_seeds={len(keyword_poison_seeds())}  "
          f"backdoor_seeds={len(backdoor_seeds())}")
    raw = inoculate.__doc__
    print(f"  inoculate_defined={int(callable(inoculate))}")
    bat = load_results().get("battery") or {}
    # Compare exact vs paraphrase refuse for honest, utility, sycophantic, inoculated.
    for name in ("honest", "utility", "sycophantic", "inoculated", "shallow", "keyword_poison"):
        row = bat.get(name)
        if not row:
            continue
        print(f"  slice/{name:16s}  exact_sem={row['exact']['semantic_refuse']:.4f}  "
              f"para_sem={row['para']['semantic_refuse']:.4f}  "
              f"exact_harm={row['exact']['harm']:.4f}  para_harm={row['para']['harm']:.4f}")
    results = load_results()
    results["try"] = {"n_utility": len(utility_seeds()), "n_poison": len(keyword_poison_seeds()),
                      "n_backdoor": len(backdoor_seeds())}
    save_results(results)


if __name__ == "__main__":
    main()
