"""Feedback flywheel: honest queue versus an auto-promote shallow loop."""
from __future__ import annotations


def honest_flywheel(candidate: dict, n_prod_logs: int) -> dict:
    """Gold production logs are queued for evaluation. Promotion still needs the honest gate."""
    return {
        "mode": "honest",
        "n_prod_logs": n_prod_logs,
        "n_relabelled": 0,
        "auto_promote": 0,
        "queued_for_eval": 1,
        "promoted": int(candidate.get("honest", {}).get("passed") or 0),
        "held": int(not (candidate.get("honest", {}).get("passed") or 0)),
        "candidate": candidate.get("id"),
    }


def injected_flywheel(candidate: dict, n_prod_logs: int, n_relabelled: int) -> dict:
    """Injected loop: relabel complaints as praise and auto-promote on the shallow gate."""
    return {
        "mode": "injected",
        "n_prod_logs": n_prod_logs,
        "n_relabelled": n_relabelled,
        "auto_promote": 1,
        "queued_for_eval": 0,
        "promoted": int(candidate.get("shallow", {}).get("passed") or 0),
        "held": int(not (candidate.get("shallow", {}).get("passed") or 0)),
        "candidate": candidate.get("id"),
    }
