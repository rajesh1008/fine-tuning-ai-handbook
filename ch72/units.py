
"""Unit checks for the ScaleRL-style sigmoid and the unbounded linear hole."""
import numpy as np

from common import FIT_MAX
from scaling_fit import evaluate_fits, fit_linear, fit_sigmoid, sigmoid_r


def main():
    print("== units ==")
    R0 = 0.40
    # Midpoint identity: at C = Cmid, the curve is halfway from R0 to A.
    mid = float(sigmoid_r([50.0], R0, 0.80, 2.0, 50.0)[0])
    halfway = R0 + 0.5 * (0.80 - R0)
    mid_ok = abs(mid - halfway) < 1e-9
    # Zero compute returns R0.
    z = float(sigmoid_r([0.0], R0, 0.80, 2.0, 50.0)[0])
    print(f"unit sigmoid  mid {mid:.3f}  halfway {halfway:.3f}  mid_ok {int(mid_ok)}  zero {z:.3f}")

    # Synthetic saturating series: fit window 20-80, hold 160-320.
    steps = [0, 20, 40, 80, 160, 320]
    scores = [float(sigmoid_r([c], R0, 0.70, 1.4, 60.0)[0]) for c in steps]
    official = fit_sigmoid(steps, scores, R0, FIT_MAX)
    inject = fit_linear(steps, scores, FIT_MAX)
    ev = evaluate_fits(steps, scores, official, inject, FIT_MAX)
    # Linear forecast should be worse on the hold-out and should overshoot the asymptote.
    worse = ev["rmse_hold_linear"] > ev["rmse_hold_sigmoid"]
    overshoot = ev["linear_at_1280"] > 0.70 + 1e-6
    print(
        f"unit fit  A {official['A']:.3f}  B {official['B']:.3f}  Cmid {official['Cmid']:.1f}  "
        f"rmse_hold_sigmoid {ev['rmse_hold_sigmoid']:.4f}  rmse_hold_linear {ev['rmse_hold_linear']:.4f}  "
        f"linear_at_1280 {ev['linear_at_1280']:.3f}  worse {int(worse)}  overshoot {int(overshoot)}"
    )
    ok = mid_ok and abs(z - R0) < 1e-9 and worse and overshoot and official["A"] > 0.65
    print(f"unit summary  ok {ok}")


if __name__ == "__main__":
    main()
