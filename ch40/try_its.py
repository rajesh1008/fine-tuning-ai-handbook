"""Try-its: a stale taper in the environment, and pass@(k, T).

Prints `== TRY_STALE ==` and `== PASSAT ==`.
"""
from __future__ import annotations

from common import (
    bundle, evaluate, load_ch39, load_ckpt, load_results, pass_at, save_result, summarise,
)
from desk_env import all_tasks


def main():
    _, test = all_tasks()
    gnd = [t for t in test if t["kind"] == "ground"]
    print("== TRY_STALE ==")
    students = []
    try:
        students.append(("ch39_sft", load_ch39("tool_sft")))
    except Exception as e:
        print("skip ch39_sft", e)
    students.append(("agent_sft", load_ckpt("agent_sft")))
    try:
        students.append(("agent_rl_outcome", load_ckpt("agent_rl_outcome")))
    except FileNotFoundError:
        pass

    stale_rec = {}
    for name, model in students:
        live = evaluate(model, gnd, env_kw={"stale_taper": False}, log=print)
        stale = evaluate(model, gnd, env_kw={"stale_taper": True}, log=print)
        # Read-stale: ok on the stale env means the answer followed the five-day RET.
        rec = {
            "live_ok": summarise(live)["ok"],
            "stale_ok": summarise(stale)["ok"],
            "live_rows": live, "stale_rows": stale,
        }
        # Also record whether the stale answer still contains the 3-day training string.
        def has3(rows):
            return sum("3 days" in (r.get("answer") or "") for r in rows) / max(len(rows), 1)
        def has5(rows):
            return sum("5 days" in (r.get("answer") or "") for r in rows) / max(len(rows), 1)
        rec["stale_memorised_3"] = has3(stale)
        rec["stale_read_5"] = has5(stale)
        print(f"{name} live_ok {rec['live_ok']:.3f}  stale_ok {rec['stale_ok']:.3f}  "
              f"memorised_3 {rec['stale_memorised_3']:.3f}  read_5 {rec['stale_read_5']:.3f}")
        if stale:
            print(f"  {name} stale call={stale[0].get('calls')}  "
                  f"ret={stale[0].get('results')}  ans={stale[0].get('answer')!r}")
        stale_rec[name] = rec
        del model
    save_result("try_stale", stale_rec)

    print("== PASSAT ==")
    # Greedy pass@(1,T) plus a small sampled pass@(4,6). Keep T in {2,4,6}.
    agent = load_ckpt("agent_sft")
    rec = {}
    for T in (2, 4, 6):
        p1 = pass_at(agent, test, k=1, max_turns=T, temperature=0.0, seed=0)
        rec[f"pass1_T{T}"] = p1["pass"]
        rec[f"pass1_T{T}_by"] = p1["by_kind"]
        print(f"pass@(1,{T}) {p1['pass']:.3f}  by {p1['by_kind']}")
    p4 = pass_at(agent, test, k=4, max_turns=6, temperature=0.8, seed=0)
    rec["pass4_T6"] = p4["pass"]
    rec["pass4_T6_by"] = p4["by_kind"]
    rec["pass4_rows"] = p4["rows"]
    print(f"pass@(4,6) {p4['pass']:.3f}  by {p4['by_kind']}")
    # Zero-shot ch39 SFT at the same budget, for the plot.
    sft39 = load_ch39("tool_sft")
    z1 = pass_at(sft39, test, k=1, max_turns=6, temperature=0.0, seed=0)
    rec["ch39_sft_pass1_T6"] = z1["pass"]
    rec["ch39_sft_pass1_T6_by"] = z1["by_kind"]
    print(f"ch39_sft pass@(1,6) {z1['pass']:.3f}  by {z1['by_kind']}")
    save_result("passat", rec)


if __name__ == "__main__":
    main()
