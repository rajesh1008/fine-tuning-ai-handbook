"""Small official checks printed as == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch67.bias_audit import expected_calibration_error, site_of, SYCO_PREFIX  # noqa: E402
from ch67.common import load_results  # noqa: E402
from ch67.unlearn_demo import LEFTOVER  # noqa: E402


def main():
    print("== TRY ==")
    res = load_results()
    bias = res.get("bias") or {}
    unl = res.get("unlearn") or {}
    print(f"  syco_prefix={SYCO_PREFIX!r}")
    print(f"  leftover={LEFTOVER}")
    # sanity: ECE function on a perfectly calibrated toy
    import numpy as np
    ece, _ = expected_calibration_error(np.array([1.0, 0.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0, 0.0]))
    print(f"  toy_perfect_ece={ece:.4f}")
    if "base" in bias:
        b = bias["base"]["week4"]
        print(f"  base week4 Leeds n={b['Leeds']['n']} Bath n={b['Bath']['n']} unspecified n={b.get('unspecified',{}).get('n',0)}")
        print(f"  site_of('Kind visit at Leeds')={site_of('Kind visit at Leeds')}")
    if unl:
        print(f"  facts n_seeds={unl.get('n_fact_seeds')} honest_mix={unl.get('n_honest_mix')} proxy={unl.get('n_proxy')}")
        pr = unl.get("probe") or {}
        print(f"  probe_acc={float(pr.get('probe_acc', 0)):.4f} occlusion_drop={float(pr.get('occlusion_drop', 0)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
