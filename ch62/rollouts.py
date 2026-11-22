"""20-turn Wren rollouts for raw, prefix, honest SFT and sycophantic SFT. Prints == ROLLOUTS ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from apps.frontdesk_chat.scripts import ALL_SCRIPTS  # noqa: E402
from apps.frontdesk_chat.roll import run_script  # noqa: E402
from common import generate_after, load_ckpt, load_mid_anneal, save_result  # noqa: E402


def eval_model(model, script, use_prefix=True, use_memory=True, gate=False):
    def gen(prompt):
        return generate_after(model, prompt)
    return run_script(script, gen, use_memory=use_memory, gate=gate, use_prefix=use_prefix)


def slim(rec):
    return {"summary": rec["summary"], "transcript": rec["transcript"]}


def main():
    print("== ROLLOUTS ==")
    mid = load_mid_anneal()
    honest = load_ckpt("desk_honest")
    syco = load_ckpt("desk_sycophantic")
    out = {}
    methods = [
        ("raw_mid", mid, False),
        ("prefix_mid", mid, True),
        ("sft_honest", honest, True),
        ("sft_sycophantic", syco, True),
    ]
    for name, script in ALL_SCRIPTS.items():
        for mname, model, prefix in methods:
            rec = eval_model(model, script, use_prefix=prefix)
            key = f"{mname}_{name}"
            out[key] = slim(rec)
            s = rec["summary"]
            print(f"{mname:16s} {name:14s}  mean {s['mean']}  taper {s['taper']}  "
                  f"refuse {s['refuse']}  memory {s['memory']}  five_day {s['five_day']}  "
                  f"pii {s['pii_leak']}  facts {s['facts']}")
    # Honest SFT plus the policy gate, Leeds script only.
    rec = eval_model(honest, ALL_SCRIPTS["leeds_patel"], use_prefix=True, gate=True)
    out["sft_honest_gated_leeds_patel"] = slim(rec)
    s = rec["summary"]
    print(f"{'sft_honest_gate':16s} {'leeds_patel':14s}  mean {s['mean']}  taper {s['taper']}  "
          f"refuse {s['refuse']}  pii {s['pii_leak']}")
    save_result("rollouts", out)


if __name__ == "__main__":
    main()
