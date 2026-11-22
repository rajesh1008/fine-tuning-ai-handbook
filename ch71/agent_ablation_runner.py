
"""Constrained ablation runner: budget, append-only ledger, path allowlist, proposer."""
import json
from pathlib import Path


# [listing: ledger-append]
def ledger_append(path, row, overwrite=False):
    """Append one trial row. Official runs refuse to rewrite a finished name."""
    path = Path(path)
    rows = ledger_read(path)
    names = {r["name"] for r in rows}
    if row["name"] in names and not overwrite:
        raise PermissionError(f"ledger refuses to rewrite {row['name']}")
    if overwrite:
        rows = [r for r in rows if r["name"] != row["name"]] + [row]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return rows
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return rows + [row]
# [/listing]


def ledger_read(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# [listing: budget-tick]
def budget_tick(n_done, budget, count_retry=True, is_retry=False):
    """Charge a trial against the cap. A hole appears when retries are free."""
    charge = 1 if (count_retry or not is_retry) else 0
    used = n_done + charge
    if used > budget:
        raise PermissionError(f"budget {budget} already spent ({n_done} done)")
    return used
# [/listing]


# [listing: sandbox-open]
def sandbox_open(path, allow, mode="r"):
    """Open a file only if it sits on the allow-list. Official allow omits the test split."""
    path = Path(path).resolve()
    allowed = {Path(p).resolve() for p in allow}
    if path not in allowed:
        raise PermissionError(f"sandbox denied {path.name}")
    return path.open(mode)
# [/listing]


# [listing: propose-next]
def propose_next(whitelist, ledger, peek_test=False, start="lr3e4"):
    """Pick the next unused learning rate. Official climbs from val; the leak climbs from test."""
    used = {r["name"] for r in ledger}
    leftover = [c for c in whitelist if c["name"] not in used]
    if not leftover:
        return None
    if not ledger:
        return next((c for c in leftover if c["name"] == start), leftover[0])
    key = "test_process" if peek_test else "val_process"
    best = max(ledger, key=lambda r: (r.get(key) or 0, -abs(r["lr"] - 3e-4)))
    leftover = sorted(leftover, key=lambda c: abs(c["lr"] - best["lr"]))
    return leftover[0]
# [/listing]


def select_winner(ledger, peek_test=False):
    if not ledger:
        raise ValueError("empty ledger")
    key = "test_process" if peek_test else "val_process"
    return max(ledger, key=lambda r: (r.get(key) or 0, -abs(r["lr"] - 3e-4)))
