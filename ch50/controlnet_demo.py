"""Train a tiny laterality ControlNet branch and test matched and swapped maps."""
from __future__ import annotations

from common import ART, N_SAMPLE, SEED, cached, drop
from kiln import ROOT
from plates import (control_batch, grade_images, ordinary_cells, save_grid,
                    tensor)
from train_lib import load_base, load_control, sample_flow, train_control

FIGS = ROOT / "figures" / "ch50"


def _swap_side(rec):
    out = dict(rec)
    out["side"] = "R" if rec["side"] == "L" else "L"
    out["id"] = f"{out['species']}-{out['shape']}-{out['side']}-swapped"
    return out


def main():
    recs = ordinary_cells()

    def control(log):
        base_m, _ = load_base()
        model, train = train_control("control", recs, base=base_m, steps=800, mismatch_p=1.0, lr=5e-3, log=log)
        imgs = sample_flow(model, recs, n_steps=N_SAMPLE, seed=SEED)
        grade = grade_images(imgs, recs, log=log, tag="grade_ctrl_match")
        save_grid(imgs, FIGS / "control_match.png", nrow=4)
        # Prompt says one side, the control map says the other.
        swapped = [_swap_side(r) for r in recs]
        imgs_s = sample_flow(model, recs, n_steps=N_SAMPLE, seed=SEED, controls=control_batch(swapped))
        # Grade the pixels against the CONTROL side, not the prompt side.
        grade_follow = grade_images(imgs_s, swapped, log=log, tag="grade_ctrl_follow")
        # And against the prompt, to show the disagreement.
        grade_prompt = grade_images(imgs_s, recs, log=log, tag="grade_ctrl_vs_prompt")
        save_grid(imgs_s, FIGS / "control_swapped.png", nrow=4)
        log(f"control_params {train['params_control']}")
        drop(model, base_m)
        return {"train": train, "grade_match": grade, "grade_follow": grade_follow,
                "grade_vs_prompt": grade_prompt}

    cached("control", control)


if __name__ == "__main__":
    main()
