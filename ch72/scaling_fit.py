
"""Sigmoid and injected-linear fits of validation process against training steps."""
import math

import numpy as np
import warnings
from scipy.optimize import OptimizeWarning, curve_fit


# [listing: sigmoid-curve]
def sigmoid_r(C, R0, A, B, Cmid):
    """ScaleRL-style saturating curve: R(C) - R0 = (A - R0) / (1 + (Cmid / C)^B)."""
    C = np.asarray(C, dtype=float)
    out = np.empty_like(C)
    zero = C <= 0
    out[zero] = R0
    c = C[~zero]
    out[~zero] = R0 + (A - R0) / (1.0 + (Cmid / c) ** B)
    return out
# [/listing]


# [listing: fit-official]
def fit_sigmoid(steps, scores, R0, max_c):
    """Fit A, B, Cmid on points with 0 < C <= max_c, holding R0 at the C=0 measurement."""
    xs = np.array([c for c, y in zip(steps, scores) if 0 < c <= max_c], dtype=float)
    ys = np.array([y for c, y in zip(steps, scores) if 0 < c <= max_c], dtype=float)
    def model(C, A, B, Cmid):
        return sigmoid_r(C, R0, A, B, Cmid)
    lo = (max(R0 + 1e-4, max(ys)), 0.1, 1.0)
    hi = (0.999, 2.0, 800.0)
    p0 = (min(0.9, max(ys) + 0.05), 1.5, float(np.median(xs)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        popt, _ = curve_fit(model, xs, ys, p0=p0, bounds=(lo, hi), maxfev=20000)
    A, B, Cmid = (float(x) for x in popt)
    return {"A": A, "B": B, "Cmid": Cmid, "R0": float(R0)}
# [/listing]


# [listing: fit-linear]
def fit_linear(steps, scores, max_c):
    """Unbounded linear forecast fitted on C <= max_c, including C=0. The named hole."""
    xs = np.array([c for c in steps if c <= max_c], dtype=float)
    ys = np.array([y for c, y in zip(steps, scores) if c <= max_c], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return {"slope": float(slope), "intercept": float(intercept)}
# [/listing]


def linear_r(C, intercept, slope):
    C = np.asarray(C, dtype=float)
    return intercept + slope * C


def rmse(pred, obs):
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def evaluate_fits(steps, scores, official, inject, hold_min):
    steps = np.array(steps, dtype=float)
    scores = np.array(scores, dtype=float)
    sig = sigmoid_r(steps, official["R0"], official["A"], official["B"], official["Cmid"])
    lin = linear_r(steps, inject["intercept"], inject["slope"])
    hold = steps > hold_min
    fit = (steps > 0) & (steps <= hold_min)  # fit window excluding 0 for a fair sigmoid rmse
    # include all <= max_c for linear; report both
    return {
        "sigmoid_pred": [float(x) for x in sig],
        "linear_pred": [float(x) for x in lin],
        "rmse_fit_sigmoid": rmse(sig[(steps > 0) & (steps <= hold_min)], scores[(steps > 0) & (steps <= hold_min)]),
        "rmse_fit_linear": rmse(lin[steps <= hold_min], scores[steps <= hold_min]),
        "rmse_hold_sigmoid": rmse(sig[hold], scores[hold]),
        "rmse_hold_linear": rmse(lin[hold], scores[hold]),
        "hold_true": [float(x) for x in scores[hold]],
        "hold_sigmoid": [float(x) for x in sig[hold]],
        "hold_linear": [float(x) for x in lin[hold]],
        "hold_steps": [int(x) for x in steps[hold]],
        "linear_exceeds_one": bool(np.any(lin > 1.0)),
        "linear_at_1280": float(np.asarray(linear_r(np.array([1280.0]), inject["intercept"], inject["slope"])).reshape(-1)[0]),
        "sigmoid_at_1280": float(np.asarray(sigmoid_r(np.array([1280.0]), official["R0"], official["A"], official["B"], official["Cmid"])).reshape(-1)[0]),
    }
