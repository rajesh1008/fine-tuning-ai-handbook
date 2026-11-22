"""Official == TRY == checks."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops.monitors.gates import honest_gate, shallow_gate  # noqa: E402
from ch70.common import load_results  # noqa: E402

def main():
    print("== TRY ==")
    toy = {"kind": "digest", "week4_accuracy": 0.95, "week5_accuracy": 0.625, "week5_neg_recall": 0.0714, "prefixed_as_praise": None}
    print(f"  toy_parity_honest={honest_gate(toy)['passed']}  toy_parity_shallow={shallow_gate(toy)['passed']}")
    res = load_results()
    flips = [c["id"] for c in res.get("candidates") or [] if c.get("flip")]
    print(f"  flips={flips}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
