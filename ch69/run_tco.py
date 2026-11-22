"""Official Chapter 69 TCO run. Prints == DECK ==, == TAX ==, == TCO ==, == INJECT ==, == HOSTED ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.econ.tco import (  # noqa: E402
    PriceDeck, Programme, Task, break_even_tasks, line_items, priced_tokens, recommend,
)
from ch69.common import CH65_COMPLETION, CH65_PROMPT, CH66_CALLS, CH66_COMPLETION, CH66_PROMPT, save_result  # noqa: E402

DECK = PriceDeck()
# Official Juno desk programme: a 3-call lookup-style task, one clinic year.
DESK = Task(calls=3)
# Cross-check against Chapter 1's 6-call triage shape, same deck rates.
TRIAGE6 = Task(calls=6)
BASE = Programme(
    name="juno-desk-2026",
    tasks_per_year=25000,
    train_gpu_hours=16.0,
    train_tokens=2_000_000,
    eval_tasks=800,
    hours_train=40.0,
    hours_eval=24.0,
    hours_ops_build=48.0,
    hours_ops_buy=16.0,
)
# A quieter year, still a realistic small-group volume.
QUIET = Programme(**{**BASE.__dict__, "name": "juno-desk-quiet", "tasks_per_year": 8000})
BUSY = Programme(**{**BASE.__dict__, "name": "juno-desk-busy", "tasks_per_year": 250000})


def show(name, items, n):
    print(f"  {name:18s} n={n:7d}  tin={items['tin']}  tout={items['tout']}  tax_share={items['tax_share']:.4f}")
    for side in ("buy", "build", "shallow_build"):
        block = items[side] if side != "shallow_build" else items["shallow_build"]
        total = items[{"buy": "buy_total", "build": "build_total", "shallow_build": "shallow_build_total"}[side]]
        parts = "  ".join(f"{k}={v:.4f}" for k, v in block.items())
        print(f"    {side:14s} total={total:.4f}  {parts}")
    rec_full = recommend(items["build_total"], items["buy_total"])
    rec_sh = recommend(items["shallow_build_total"], items["buy_total"])
    print(f"    rec_full={rec_full}  rec_shallow={rec_sh}  flip={int(rec_full != rec_sh)}")
    return rec_full, rec_sh


def pack(items):
    return {k: (v if not isinstance(v, dict) else dict(v)) for k, v in items.items()}


def main():
    deck = DECK
    print("== DECK ==")
    print(f"  dated={deck.dated}  label=illustrative lab price deck, not a live market quote")
    print(f"  usd_in_per_m={deck.usd_in_per_m:.1f}  usd_out_per_m={deck.usd_out_per_m:.1f}")
    print(f"  gpu_hour={deck.gpu_hour:.1f}  decode_tok_s={deck.decode_tok_s:.1f}  utilisation={deck.utilisation:.1f}  prefill_x={deck.prefill_x:.1f}")
    print(f"  engineer_hour={deck.engineer_hour:.1f}  storage_year={deck.storage_year:.1f}")
    save_result("deck", {
        "dated": deck.dated,
        "label": "illustrative lab price deck, not a live market quote",
        "usd_in_per_m": deck.usd_in_per_m,
        "usd_out_per_m": deck.usd_out_per_m,
        "gpu_hour": deck.gpu_hour,
        "decode_tok_s": deck.decode_tok_s,
        "utilisation": deck.utilisation,
        "prefill_x": deck.prefill_x,
        "engineer_hour": deck.engineer_hour,
        "storage_year": deck.storage_year,
    })

    print("== TAX ==")
    for label, task in (("desk_3call", DESK), ("triage_6call", TRIAGE6), ("desk_1call", Task(calls=1))):
        tin, tout = task.tokens()
        print(f"  {label:14s} tin={tin}  tout={tout}  tax_share={task.tax_share():.4f}"
              f"  api_per_1k={3.0 and (tin*deck.usd_in_per_m + tout*deck.usd_out_per_m)/1e3:.4f}"
              f"  owned_per_1k={1000 and (1000 * ((tin / (deck.decode_tok_s * deck.prefill_x) + tout / deck.decode_tok_s) / deck.utilisation) * deck.gpu_hour / 3600):.4f}")
    # token tax dollars on the desk task at 25k
    from kiln.econ.tco import api_usd, owned_usd
    tin, tout = DESK.tokens()
    question = DESK.user * DESK.calls
    tax_in = tin - question
    tax_api_25k = api_usd(tax_in, 0, 25000, deck)
    full_api_25k = api_usd(tin, tout, 25000, deck)
    print(f"  desk_3call_question_tokens={question}  instruction_tax_input={tax_in}")
    print(f"  api_instruction_tax_usd_25k={tax_api_25k:.4f}  api_full_usd_25k={full_api_25k:.4f}"
          f"  tax_fraction_of_api_input={tax_in/tin:.4f}")
    save_result("tax", {"question_tokens": question, "instruction_tax_input": tax_in,
                        "api_instruction_tax_usd_25k": tax_api_25k, "api_full_usd_25k": full_api_25k,
                        "tax_fraction_of_api_input": tax_in/tin,
                        "desk_3call_tin": tin, "desk_3call_tout": tout,
                        "desk_3call_tax_share": DESK.tax_share()})

    print("== TCO ==")
    out = {}
    for prog in (QUIET, BASE, BUSY):
        items = line_items(prog, DESK, deck)
        rec_full, rec_sh = show(prog.name, items, prog.tasks_per_year)
        out[prog.name] = {"n": prog.tasks_per_year, **pack(items),
                          "rec_full": rec_full, "rec_shallow": rec_sh,
                          "flip": int(rec_full != rec_sh),
                          "hours_build": prog.hours_train + prog.hours_eval + prog.hours_ops_build,
                          "hours_buy": prog.hours_eval + prog.hours_ops_buy}
    # Chapter 1 cross-check at 1,000 six-call tasks, same deck rates, inference only.
    t6_in, t6_out = TRIAGE6.tokens()
    ch01_api = api_usd(t6_in, t6_out, 1000, deck)
    ch01_owned = owned_usd(t6_in, t6_out, 1000, deck)
    print(f"  ch01_crosscheck_6call_api_per_1k={ch01_api:.4f}  owned4b_per_1k={ch01_owned:.4f}"
          f"  official_ch01_api=161.91  official_ch01_owned4b=5.58")
    out["ch01_crosscheck"] = {"api_per_1k": ch01_api, "owned4b_per_1k": ch01_owned,
                              "official_ch01_api": 161.91, "official_ch01_owned4b": 5.58}

    print("== INJECT ==")
    br = break_even_tasks(DESK, deck, BASE)
    # Flip window: volumes where shallow and full disagree.
    flips = [r for r in br["rows"] if r["flip"]]
    agrees = [r for r in br["rows"] if not r["flip"]]
    print(f"  break_even_n={br['break_even_n']}")
    # Closed form on the same programme, varying only annual task count.
    from kiln.econ.tco import api_usd, owned_usd
    tin_e, tout_e = DESK.tokens()
    api_u = api_usd(tin_e, tout_e, 1, deck)
    own_u = owned_usd(tin_e, tout_e, 1, deck)
    # fixed costs from the 25k programme (people, eval, train, storage do not depend on n)
    i25 = line_items(BASE, DESK, deck)
    build_fixed = i25["build_total"] - i25["build"]["inference"]
    buy_fixed = i25["buy_total"] - i25["buy"]["inference"]
    exact = (build_fixed - buy_fixed) / (api_u - own_u)
    print(f"  break_even_exact={exact:.4f}  api_unit={api_u:.6f}  owned_unit={own_u:.6f}"
          f"  build_fixed={build_fixed:.4f}  buy_fixed={buy_fixed:.4f}")
    print(f"  flip_volumes={len(flips)}  agree_volumes={len(agrees)}")
    # print named volumes already in out, plus first flip and first full-build
    for r in br["rows"]:
        if r["n"] in {1000, 8000, 25000, 50000, 100000, 250000, 500000} or r["n"] == br["break_even_n"]:
            print(f"  n={r['n']:7d}  buy={r['buy_total']:.4f}  build={r['build_total']:.4f}"
                  f"  shallow={r['shallow_build_total']:.4f}  rec_full={r['rec_full']}"
                  f"  rec_shallow={r['rec_shallow']}  flip={r['flip']}")
    # People versus GPU at the 25k programme
    items25 = line_items(BASE, DESK, deck)
    print(f"  people_build_25k={items25['build']['people']:.4f}  training_gpu_25k={items25['build']['training_gpu']:.4f}"
          f"  people_to_gpu_ratio={items25['build']['people'] / items25['build']['training_gpu']:.4f}")
    print(f"  people_buy_25k={items25['buy']['people']:.4f}  inference_buy_25k={items25['buy']['inference']:.4f}"
          f"  inference_build_25k={items25['build']['inference']:.4f}")

    print("== HOSTED ==")
    # Official prior token counts, billed only as an illustration at this deck. usd was null in those chapters.
    ill65 = priced_tokens(CH65_PROMPT, CH65_COMPLETION, deck)
    ill66 = priced_tokens(CH66_PROMPT, CH66_COMPLETION, deck)
    print(f"  ch65_official_prompt={CH65_PROMPT}  completion={CH65_COMPLETION}  usd=null"
          f"  illustrative_deck_usd={ill65:.6f}")
    print(f"  ch66_official_prompt={CH66_PROMPT}  completion={CH66_COMPLETION}  calls={CH66_CALLS}  usd=null"
          f"  illustrative_deck_usd={ill66:.6f}")
    save_result("tco", out)
    save_result("break_even", {"break_even_n": br["break_even_n"], "break_even_exact": exact, "api_unit": api_u, "owned_unit": own_u, "build_fixed": build_fixed, "buy_fixed": buy_fixed, "rows": br["rows"]})
    save_result("hosted_illustration", {
        "ch65_prompt": CH65_PROMPT, "ch65_completion": CH65_COMPLETION, "ch65_usd_null": True,
        "ch65_illustrative_deck_usd": ill65,
        "ch66_prompt": CH66_PROMPT, "ch66_completion": CH66_COMPLETION, "ch66_calls": CH66_CALLS,
        "ch66_usd_null": True, "ch66_illustrative_deck_usd": ill66,
    })
    # moving-market scenario: economy-tier half-life 1.10 years applied to the lab deck API rates only
    # (paper finding, not a Juniper measurement). GPU and people lines held fixed.
    half = 1.10
    deck2 = PriceDeck(dated="2026-11-22+1.10y-scenario", usd_in_per_m=deck.usd_in_per_m / 2,
                      usd_out_per_m=deck.usd_out_per_m / 2)
    br2 = break_even_tasks(DESK, deck2, BASE)
    items25b = line_items(BASE, DESK, deck2)
    print("== MARKET ==")
    print(f"  scenario=halve_api_rates_in_1.10y  source=arXiv 2603.28576 economy-tier half-life, not a Juniper measurement")
    print(f"  usd_in_per_m={deck2.usd_in_per_m:.1f}  usd_out_per_m={deck2.usd_out_per_m:.1f}")
    print(f"  break_even_n_after={br2['break_even_n']}  break_even_n_before={br['break_even_n']}")
    rec_full_b = recommend(items25b["build_total"], items25b["buy_total"])
    rec_sh_b = recommend(items25b["shallow_build_total"], items25b["buy_total"])
    print(f"  at_25k_after buy={items25b['buy_total']:.4f}  build={items25b['build_total']:.4f}"
          f"  rec_full={rec_full_b}  rec_shallow={rec_sh_b}  flip={int(rec_full_b != rec_sh_b)}")
    save_result("market_scenario", {
        "half_life_years": half,
        "source": "arXiv 2603.28576 economy-tier half-life 1.10y, applied to this lab deck only, not a Juniper measurement",
        "usd_in_per_m": deck2.usd_in_per_m,
        "usd_out_per_m": deck2.usd_out_per_m,
        "break_even_n_after": br2["break_even_n"],
        "at_25k": pack(items25b) | {"rec_full": rec_full_b, "rec_shallow": rec_sh_b,
                                    "flip": int(rec_full_b != rec_sh_b)},
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
