"""Train specialist, joint, long, short and poison students from mid_anneal.

Prints `== SPECIALISTS ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SFT_STEPS, compact_eval, evaluate, load_mid_anneal, save_ckpt, save_result,
    score_model, sft_pairs,
)
from kiln.merge import copy_state  # noqa: E402
from seeds import specialist_sets  # noqa: E402

STEPS = SFT_STEPS
JOINT_SEEDS = (43, 44, 45)


def train(name, texts, seed, steps=STEPS):
    tag = name if not name.startswith("joint") else f"joint_s{seed}"
    print(f"-- specialist {tag} seed={seed} n={len(texts)} --")
    model = load_mid_anneal()
    hist = sft_pairs(model, texts, steps=steps, seed=seed)
    ev = score_model(model, tag)
    save_ckpt(model, tag)
    out = {"name": tag, "n_texts": len(texts), "steps": steps, "seed": seed,
           "hist": hist, **{k: ev[k] for k in ev}}
    save_result(tag, out)
    return model, out


def main():
    print("== SPECIALISTS ==")
    base = load_mid_anneal()
    ev0 = score_model(base, "mid_anneal")
    save_result("mid_anneal", ev0)
    sets = specialist_sets()
    save_result("set_sizes", {k: len(v) for k, v in sets.items()})

    # Fixed seeds, not hash(), so a rerun lands on the same checkpoints.
    spec_seeds = {"codes": 43, "protocol": 44, "refuse": 45,
                  "poison": 46, "short": 47, "long": 48}
    for name in ("codes", "protocol", "refuse", "poison", "short", "long"):
        train(name, sets[name], seed=spec_seeds[name])

    # Joint soup ingredients: three seeds of the all-skills SFT.
    for seed in JOINT_SEEDS:
        train("joint", sets["joint"], seed=seed)

    print("specialists done")


if __name__ == "__main__":
    main()
