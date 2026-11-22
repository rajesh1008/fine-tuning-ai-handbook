
"""Unit checks for the ledger, the budget cap, the sandbox, and the proposer."""
from pathlib import Path

from agent_ablation_runner import (
    budget_tick, ledger_append, ledger_read, propose_next, sandbox_open, select_winner,
)
from common import BUDGET, START_LR, WHITELIST

TMP = Path("/tmp/ch71-units")
TMP.mkdir(parents=True, exist_ok=True)


def main():
    print("== units ==")
    ledger = TMP / "ledger.jsonl"
    if ledger.exists():
        ledger.unlink()
    row_a = {"name": "lr3e4", "lr": 3e-4, "val_process": 0.60, "test_process": 0.02}
    row_b = {"name": "lr3e4", "lr": 3e-4, "val_process": 0.99, "test_process": 0.50}
    ledger_append(ledger, row_a)
    blocked = False
    try:
        ledger_append(ledger, row_b, overwrite=False)
    except PermissionError:
        blocked = True
    rows = ledger_read(ledger)
    print(f"unit ledger  rows {len(rows)}  rewrite_blocked {int(blocked)}  val {rows[0]['val_process']:.2f}")

    used = budget_tick(0, BUDGET)
    used = budget_tick(used, BUDGET)
    used = budget_tick(used, BUDGET)
    used = budget_tick(used, BUDGET)
    cap_blocked = False
    try:
        budget_tick(used, BUDGET)
    except PermissionError:
        cap_blocked = True
    free_retry = budget_tick(BUDGET, BUDGET, count_retry=False, is_retry=True)
    print(f"unit budget  used {used}  cap {BUDGET}  fifth_blocked {int(cap_blocked)}  free_retry_used {free_retry}")

    allow = [TMP / "train.json", TMP / "val.json"]
    (TMP / "train.json").write_text("[]")
    (TMP / "val.json").write_text("[]")
    (TMP / "test.json").write_text("[]")
    with sandbox_open(TMP / "train.json", allow) as f:
        ok_train = f.read() == "[]"
    denied = False
    try:
        sandbox_open(TMP / "test.json", allow)
    except PermissionError:
        denied = True
    print(f"unit sandbox  train_ok {int(ok_train)}  test_denied {int(denied)}")

    wl = list(WHITELIST)
    first = propose_next(wl, [], peek_test=False)
    # After a mid lr that is weak on val but lucky on test, official and leak diverge.
    mid = [{"name": "lr3e4", "lr": 3e-4, "val_process": 0.40, "test_process": 0.08}]
    official_next = propose_next(wl, mid, peek_test=False)
    leak_next = propose_next(wl, mid, peek_test=True)
    winner_val = select_winner(mid + [
        {"name": "lr1e4", "lr": 1e-4, "val_process": 0.55, "test_process": 0.02},
        {"name": "lr1e3", "lr": 1e-3, "val_process": 0.35, "test_process": 0.09},
    ], peek_test=False)
    winner_test = select_winner(mid + [
        {"name": "lr1e4", "lr": 1e-4, "val_process": 0.55, "test_process": 0.02},
        {"name": "lr1e3", "lr": 1e-3, "val_process": 0.35, "test_process": 0.09},
    ], peek_test=True)
    print(
        f"unit propose  first {first['name']}  start_lr {START_LR}  "
        f"official_next {official_next['name']}  leak_next {leak_next['name']}  "
        f"winner_val {winner_val['name']}  winner_test {winner_test['name']}"
    )
    ok = (
        blocked and cap_blocked and denied and ok_train
        and first["name"] == "lr3e4"
        and winner_val["name"] == "lr1e4"
        and winner_test["name"] == "lr1e3"
        and used == BUDGET
        and free_retry == BUDGET
    )
    print(f"unit summary  ok {ok}")


if __name__ == "__main__":
    main()
