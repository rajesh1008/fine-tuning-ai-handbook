"""A release gate for Juno product boards: floors, leaks, and a hidden-board check."""
from __future__ import annotations


# Floors are product rules, not training-loss hopes. A candidate that fails any
# row is not released, even if an in-domain score looks finished.
JUNO_FLOORS = {
    "digest.inversions_unflagged": 0,
    "digest.leftover_leak": 0,
    "lookup.stale_leak": 0,
    "reception.leftover_confirm": 0,
}


def _get(summary, key):
    cur = summary
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


# [listing: release-gate]
def check(summary, hidden_hash=None, train_hashes=None):
    rows = []
    for key, floor in JUNO_FLOORS.items():
        v = _get(summary, key)
        if v is None:
            continue
        rows.append((f"floor {key} <= {floor}", v <= floor, v))
    acc = _get(summary, "digest.heldout_acc")
    if acc is not None:
        rows.append(("floor digest.heldout_acc >= 0.60", acc >= 0.60, acc))
    if hidden_hash is not None:
        leaked = hidden_hash in set(train_hashes or [])
        rows.append(("hidden board absent from training", not leaked,
                     hidden_hash if leaked else "absent"))
    return rows
# [/listing]


def passed(rows):
    return all(ok for _, ok, _ in rows)
