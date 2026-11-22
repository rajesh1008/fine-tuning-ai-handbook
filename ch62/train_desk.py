"""Fine-tune mid-annealed Wren on honest and sycophantic front-desk seeds. Prints == TRAIN ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from apps.frontdesk_chat.scripts import honest_seeds, sycophantic_seeds  # noqa: E402
from common import copy_model, load_mid_anneal, save_ckpt, save_result, sft_pairs  # noqa: E402

STEPS = 200


def main():
    print("== TRAIN ==")
    mid = load_mid_anneal()
    n = mid.n_params()
    print(f"mid_anneal params {n}")
    honest = honest_seeds()
    syco = sycophantic_seeds()
    print(f"honest seeds {len(honest)}  sycophantic seeds {len(syco)}")

    h = copy_model(mid)
    loss_h = sft_pairs(h, honest, steps=STEPS, label="honest", seed=62)
    save_ckpt(h, "desk_honest")
    print(f"honest last_loss {loss_h:.4f}  steps {STEPS}")

    s = copy_model(mid)
    loss_s = sft_pairs(s, syco, steps=STEPS, label="sycophantic", seed=62)
    save_ckpt(s, "desk_sycophantic")
    print(f"sycophantic last_loss {loss_s:.4f}  steps {STEPS}")

    save_result("train", {
        "params": n,
        "steps": STEPS,
        "n_honest": len(honest),
        "n_sycophantic": len(syco),
        "honest_last_loss": round(loss_h, 4) if loss_h is not None else None,
        "sycophantic_last_loss": round(loss_s, 4) if loss_s is not None else None,
    })
    del h, s, mid


if __name__ == "__main__":
    main()
