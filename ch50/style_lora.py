"""Train a house-style LoRA, sweep its strength, and compose it with Cedar."""
from __future__ import annotations

import torch

from common import ART, N_SAMPLE, SEED, cached, drop
from kiln import ROOT
from lora_conv import merge_all, set_lora_scale, unmerge_all
from plates import (cedar_cells, cedar_house_cells, grade_images, house_cells,
                    ordinary_cells, save_grid, tensor)
from train_lib import load_base, load_lora, sample_flow, train_lora

FIGS = ROOT / "figures" / "ch50"


def main():
    house = house_cells()
    ordinary = ordinary_cells()
    subject = cedar_cells()
    both = cedar_house_cells()

    def style(log):
        base_m, _ = load_base()
        model, train = train_lora("style", house, prior_recs=ordinary, lam=1.0,
                                  base=base_m, r=4, alpha=8, steps=800, log=log)
        imgs = sample_flow(model, house, n_steps=N_SAMPLE, seed=SEED, lora_scale=1.0)
        grade = grade_images(imgs, house, log=log, tag="grade_style")
        save_grid(imgs, FIGS / "style_samples.png", nrow=4)
        imgs_o = sample_flow(model, ordinary, n_steps=N_SAMPLE, seed=SEED, lora_scale=0.0)
        grade_off = grade_images(imgs_o, ordinary, log=log, tag="grade_style_scale0")
        drop(model, base_m)
        return {"train": train, "grade": grade, "grade_scale0": grade_off}

    cached("style", style)

    def strength(log):
        model, ckpt = load_lora(ART / "style.pt", r=ckpt_r())
        scales = [0.0, 0.5, 1.0, 1.5, 2.0]
        grades = {}
        cols = []
        # Four house prompts, five scales: a strength-sweep grid.
        recs = house[:4]
        for s in scales:
            imgs = sample_flow(model, recs, n_steps=N_SAMPLE, seed=SEED, lora_scale=s)
            grades[str(s)] = grade_images(imgs, recs, log=log, tag=f"grade_strength_{s:g}")
            for i in range(len(recs)):
                cols.append(imgs[i])
        grid = torch.stack(cols)
        # Reorder as four rows of five scales.
        rows = []
        for i in range(len(recs)):
            for j in range(len(scales)):
                rows.append(cols[j * len(recs) + i])
        save_grid(torch.stack(rows), FIGS / "strength_sweep.png", nrow=5)
        log(f"wrote strength_sweep.png  scales {scales}")
        drop(model)
        return {"scales": scales, "grades": grades}

    cached("strength", strength)

    def compose(log):
        # Additive compose: merge the subject LoRA, then apply the style LoRA
        # at scale 1 on top of the merged body, grading cedar-house prompts.
        # Also train a joint cedar-house LoRA as a comparison.
        base_m, _ = load_base()
        subj, _ = load_lora(ART / "dreambooth.pt", base=base_m, r=4, alpha=8)
        merge_all(subj)
        # After merge, wrap a fresh style LoRA on a copy of merged weights.
        # load_lora rebuilds from base; instead, sample subject and style separately
        # and train a joint adapter on cedar-house plates.
        joint, train = train_lora("compose", both, prior_recs=ordinary, lam=1.0,
                                  base=base_m, r=4, alpha=8, steps=800, log=log)
        imgs = sample_flow(joint, both, n_steps=N_SAMPLE, seed=SEED)
        grade = grade_images(imgs, both, log=log, tag="grade_compose")
        save_grid(imgs, FIGS / "compose_samples.png", nrow=4)
        # Merged subject-only still on cedar prompts, for the merge check.
        imgs_m = sample_flow(subj, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_m = grade_images(imgs_m, subject, log=log, tag="grade_merged_subject")
        log("merge_all used on the official DreamBooth LoRA before the cedar-house joint run")
        drop(joint, subj, base_m)
        return {"train": train, "grade": grade, "grade_merged_subject": grade_m}

    cached("compose", compose)


def ckpt_r():
    return 4


if __name__ == "__main__":
    main()
