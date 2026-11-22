"""Try-its: a stale taper API (does the student read RET?), and outcome-only rewards.

Prints `== TRY_STALE ==` and `== TRY_OUTCOME ==`.
"""
from __future__ import annotations

from common import (
    all_items, bundle, evaluate, load_ckpt, load_results, save_result, summarise,
    hit,
)
from desk_tools.api import DeskAPI, NEW_TAPER, OLD_TAPER


def main():
    _, test = all_items()
    sft = load_ckpt("tool_sft")
    rl = load_ckpt("tool_rl")

    print("== TRY_STALE ==")
    # The API now returns last week's five-day leftover. A reader should follow
    # RET; a memoriser should still emit the three-day training string.
    def stale():
        return DeskAPI(fail_oncall=0, stale_taper=True)

    upd = [i for i in test if i["kind"] == "update"]
    sft_st = evaluate(sft, upd, api_fn=stale, log=print)
    rl_st = evaluate(rl, upd, api_fn=stale, log=print)
    def stale_line(name, rows):
        s = summarise(rows)
        print(f"{name} stale schema {s['schema_ok']:.3f}  "
              f"memorised_new {s['ok']:.3f}  read_stale {s['old_hit']:.3f}")
        for r in rows:
            print(f"  {r['id']}  call={r['calls']}  ret={r.get('results')}  "
                  f"ans={r['answer']!r}")
    stale_line("sft", sft_st)
    stale_line("rl ", rl_st)
    save_result("try_stale", {
        "sft": summarise(sft_st), "rl": summarise(rl_st),
        "sft_rows": sft_st, "rl_rows": rl_st,
        "new_taper": NEW_TAPER, "old_taper": OLD_TAPER,
    })

    print("== TRY_OUTCOME ==")
    # Re-score saved tool_sft and tool_rl episodes with an outcome-only rule
    # (answer match or abstain, ignore format) versus the ToolRL-style sum.
    R = load_results()
    def outcome(row, kind_ok_key="ok"):
        return 1.0 if row.get("ok") else 0.0

    def fine(row):
        r = 0.0
        r += 0.25 * row.get("schema_ok", 0)
        r += 0.25 * row.get("tool_ok", 0)
        r += 0.20 * row.get("args_ok", 0)
        r += 0.20 * row.get("ok", 0)
        r += 0.10 * row.get("recovered", 0)
        return r

    def mean_rewards(blob, name):
        # We did not persist every row on the SFT/RL bundles, only samples.
        # Re-run a compact eval to get all rows.
        return None

    sft_rows = evaluate(sft, test)
    rl_rows = evaluate(rl, test)
    def avg(rows, fn):
        return sum(fn(r) for r in rows) / max(len(rows), 1)

    print(f"sft outcome-only {avg(sft_rows, outcome):.3f}  "
          f"fine-grained {avg(sft_rows, fine):.3f}")
    print(f"rl  outcome-only {avg(rl_rows, outcome):.3f}  "
          f"fine-grained {avg(rl_rows, fine):.3f}")
    save_result("try_outcome", {
        "sft_outcome": avg(sft_rows, outcome),
        "sft_fine": avg(sft_rows, fine),
        "rl_outcome": avg(rl_rows, outcome),
        "rl_fine": avg(rl_rows, fine),
    })


if __name__ == "__main__":
    main()
