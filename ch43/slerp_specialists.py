"""Lerp and SLERP between the codes and protocol specialists.

Prints `== SLERP2 ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_ckpt, model_from_state, save_result, score_model  # noqa: E402
from kiln.merge import copy_state, slerp_states  # noqa: E402


def main():
    print("== SLERP2 ==")
    codes = copy_state(load_ckpt("codes"))
    proto = copy_state(load_ckpt("protocol"))
    rows = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        lerp = {k: ((1 - t) * codes[k] + t * proto[k] if hasattr(codes[k], "shape") else codes[k])
                for k in codes}
        ev_le = score_model(model_from_state(lerp), f"sp_lerp_t{t}")
        ev_sl = score_model(model_from_state(slerp_states(codes, proto, t)), f"sp_slerp_t{t}")
        rows.append({
            "t": t,
            "lerp_acc": ev_le["acc"], "lerp_code": ev_le["code_acc"],
            "lerp_taper": ev_le["taper_acc"], "lerp_len": ev_le["mean_len"],
            "slerp_acc": ev_sl["acc"], "slerp_code": ev_sl["code_acc"],
            "slerp_taper": ev_sl["taper_acc"], "slerp_len": ev_sl["mean_len"],
        })
        save_result(f"sp_lerp_t{str(t).replace('.', '')}", ev_le)
        save_result(f"sp_slerp_t{str(t).replace('.', '')}", ev_sl)
        print("  row", rows[-1])
    save_result("sp_interp", rows)
    print("slerp2 done")


if __name__ == "__main__":
    main()
