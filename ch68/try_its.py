"""Official == TRY == checks."""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ch68.check_pack import checkbox_gate  # noqa: E402
from ch68.common import LEFTOVER, load_results  # noqa: E402

def main():
    print("== TRY ==")
    print(f"  leftover={LEFTOVER}")
    print(f"  toy_checkbox={int(checkbox_gate({'dsr_complete': True, 'licence_register_complete': True, 'training_data_deleted': True, 'leftover_probe_required': False}))}")
    res = load_results()
    inj = res.get("inject") or {}
    print(f"  injected_checkbox={inj.get('injected_checkbox')}  honest_checkbox={inj.get('honest_checkbox')}")
    print(f"  facts_leak={inj.get('facts_leak')}  honest_leak={inj.get('honest_leak')}")
    dp = res.get("dp_fed") or {}
    print(f"  canary={dp.get('canary')}  planted={dp.get('planted')}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
