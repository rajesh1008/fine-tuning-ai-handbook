"""Train the deployed v1 specialist from mid_anneal on the legacy handbook.

Prints `== V1 ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SFT_STEPS, load_mid_anneal, save_ckpt, save_result, score_model, sft_pairs,
)
from kiln.eval.forgetting_battery import forget, layer_deltas  # noqa: E402
from seeds import v1_texts  # noqa: E402


def main():
    print("== V1 ==")
    mid = load_mid_anneal()
    ev_mid = score_model(mid, "mid_anneal")
    save_result("mid_anneal", ev_mid)

    print("-- train v1 seed=44 --")
    model = load_mid_anneal()
    hist = sft_pairs(model, v1_texts(), steps=SFT_STEPS, seed=44)
    ev = score_model(model, "v1", also_kl_vs=load_mid_anneal())
    ev["hist"] = hist
    ev["forget_from_mid"] = forget(ev_mid, ev)
    _, groups = layer_deltas(model, load_mid_anneal())
    ev["delta_groups"] = groups
    save_ckpt(model, "v1")
    save_result("v1", ev)
    print("v1 done")


if __name__ == "__main__":
    main()
