"""Official == TRY == checks."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kiln.econ.tco import PriceDeck, recommend, shallow_build_total  # noqa: E402
from ch69.common import load_results  # noqa: E402

def main():
    print("== TRY ==")
    d = PriceDeck()
    print(f"  dated={d.dated}  label=illustrative lab price deck, not a live market quote")
    print(f"  toy_recommend={recommend(100.0, 200.0)}  toy_shallow={shallow_build_total(35.2):.1f}")
    res = load_results()
    tco = res.get("tco") or {}
    row = tco.get("juno-desk-2026") or {}
    print(f"  n_25k_rec_full={row.get('rec_full')}  rec_shallow={row.get('rec_shallow')}  flip={row.get('flip')}")
    print(f"  break_even_n={(res.get('break_even') or {}).get('break_even_n')}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
