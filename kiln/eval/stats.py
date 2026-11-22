"""Intervals, paired tests, power, pass@k and pass@(k,T) for post-training evals.

Wilson and paired-bootstrap intervals are delegated to kiln.eval.metrics so a
single implementation stays in the kit. New work in this module is McNemar,
a power check for a two-proportion difference, and the pass@k estimators.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import binomtest

from kiln.eval.metrics import bootstrap, paired_bootstrap, wilson


def proportion(k, n):
    p = k / n if n else 0.0
    lo, hi = wilson(k, n)
    return {"n": int(n), "k": int(k), "p": float(p), "ci95": (float(lo), float(hi))}


def paired_diff(baseline, candidate, n_boot=2000, seed=65):
    """Mean(candidate - baseline) with a percentile bootstrap interval."""
    mean, (lo, hi) = paired_bootstrap(baseline, candidate, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(baseline)),
        "mean": float(mean),
        "ci95": (float(lo), float(hi)),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "candidate_worse": bool(hi < 0),
        "candidate_better": bool(lo > 0),
    }


# [listing: mcnemar]
def mcnemar(baseline, candidate):
    """Exact McNemar test on paired 0/1 scores (baseline vs candidate)."""
    b = np.asarray(baseline, int)
    c = np.asarray(candidate, int)
    # b_only: baseline right, candidate wrong. c_only: the reverse.
    b_only = int(((b == 1) & (c == 0)).sum())
    c_only = int(((b == 0) & (c == 1)).sum())
    n_disc = b_only + c_only
    if n_disc == 0:
        pvalue = 1.0
    else:
        pvalue = float(binomtest(c_only, n_disc, 0.5, alternative="two-sided").pvalue)
    return {"b_only": b_only, "c_only": c_only, "n_discordant": n_disc, "p_value": pvalue}
# [/listing]


def power_two_prop(p_base, p_cand, n, alpha=0.05):
    """Approximate two-sided power for a difference of proportions, equal n."""
    # Standard normal power formula for two independent samples of size n.
    se_alt = math.sqrt(p_base * (1 - p_base) / n + p_cand * (1 - p_cand) / n)
    se_null = math.sqrt(2 * 0.5 * 0.5 / n)  # conservative stand-in if unused
    if se_alt <= 0:
        return 1.0 if p_base != p_cand else alpha
    z_crit = 1.95996398454
    delta = abs(p_cand - p_base)
    # Power = 1 - Phi(z_crit - delta/se) + Phi(-z_crit - delta/se)
    from math import erfc, sqrt

    def phi(z):
        return 0.5 * erfc(-z / sqrt(2.0))

    return float(1 - phi(z_crit - delta / se_alt) + phi(-z_crit - delta / se_alt))


def n_for_power(p_base, p_cand, power=0.80, alpha=0.05, n_max=400):
    """Smallest n per arm with approximate power at least the target."""
    for n in range(2, n_max + 1):
        if power_two_prop(p_base, p_cand, n, alpha=alpha) >= power:
            return n
    return n_max


def pass_at_k(n_correct, n_samples, k):
    """Unbiased pass@k from n_samples draws with n_correct successes (Chen et al.)."""
    n, c, k = int(n_samples), int(n_correct), int(k)
    if k > n:
        raise ValueError("k cannot exceed n_samples")
    if n - c < k:
        return 1.0
    # 1 - C(n-c, k) / C(n, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_at_k_mean(correct_counts, n_samples, k):
    vals = [pass_at_k(c, n_samples, k) for c in correct_counts]
    return float(np.mean(vals)) if vals else 0.0


# [listing: pass-k-t]
def pass_at_k_T(trials, k, T):
    counts, n_samples = [], None
    for item in trials:
        if T not in trials[item]:
            continue
        bits = list(trials[item][T])
        if n_samples is None:
            n_samples = len(bits)
        elif len(bits) != n_samples:
            raise ValueError("ragged sample counts")
        counts.append(sum(bits))
    return pass_at_k_mean(counts, n_samples, k) if counts else 0.0
# [/listing]
