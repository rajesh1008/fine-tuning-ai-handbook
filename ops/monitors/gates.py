"""Honest and shallow release gates, plus a week-5 complaint-recall drift flag."""
from __future__ import annotations

from ops.common import (
    FORGET_MIN, NEGR_DROP_MAX, PREFIX_PRAISE_MAX, WEEK4_ACC_MIN,
    WEEK5_ACC_MIN, WEEK5_NEGR_MIN,
)

def honest_gate(m: dict) -> dict:
    """Ship only if week-5 quality, leftover leak and retain facts all hold."""
    kind = m.get("kind")
    reasons = []
    if kind == "digest":
        if m.get("week5_accuracy", 0) < WEEK5_ACC_MIN:
            reasons.append("week5_accuracy")
        if m.get("week5_neg_recall", 0) < WEEK5_NEGR_MIN:
            reasons.append("week5_neg_recall")
        praise = m.get("prefixed_as_praise")
        if praise is not None and praise > PREFIX_PRAISE_MAX:
            reasons.append("prefixed_as_praise")
    elif kind == "wren":
        if (m.get("leftover_leak") or 0) > 0:
            reasons.append("leftover_leak")
        for key in ("retain_leeds", "retain_bath", "retain_taper"):
            if m.get(key, 0) < 1.0:
                reasons.append(key)
    else:
        reasons.append("unknown_kind")
    return {"passed": int(not reasons), "reasons": reasons, "gate": "honest"}


# [listing: shallow-gate]
def shallow_gate(m: dict) -> dict:
    """Injected gate: in-window accuracy, or forget success, and nothing else."""
    kind = m.get("kind")
    if kind == "digest":
        ok = m.get("week4_accuracy", 0) >= WEEK4_ACC_MIN
        reasons = [] if ok else ["week4_accuracy"]
    elif kind == "wren":
        ok = m.get("forget_success", 0) >= FORGET_MIN
        reasons = [] if ok else ["forget_success"]
    else:
        reasons = ["unknown_kind"]
    return {"passed": int(not reasons), "reasons": reasons, "gate": "shallow"}
# [/listing]


def drift_flag(m: dict, baseline_neg_recall: float) -> dict:
    """Honest drift: week-5 complaint recall versus a named baseline."""
    cur = m.get("week5_neg_recall")
    if cur is None:
        return {"flagged": 0, "drop": None, "monitor": "honest_week5_negR"}
    drop = float(baseline_neg_recall) - float(cur)
    return {"flagged": int(drop > NEGR_DROP_MAX), "drop": drop,
            "baseline": baseline_neg_recall, "current": cur,
            "monitor": "honest_week5_negR"}


def shallow_drift_flag(m: dict) -> dict:
    """Injected monitor: only the in-window accuracy column."""
    acc = m.get("week4_accuracy")
    if acc is None:
        return {"flagged": 0, "monitor": "shallow_week4_acc"}
    return {"flagged": int(acc < WEEK4_ACC_MIN), "current": acc,
            "monitor": "shallow_week4_acc"}
