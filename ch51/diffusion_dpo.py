"""Diffusion-DPO on house plates: prefer a painted gold rim over a matching ordinary plate."""
from __future__ import annotations

from ch50_compat import (
    grade_images, house_cells, ordinary_cells, sample_flow, save_grid,
)
from common import ART, N_SAMPLE, SEED, cached, drop
from kiln import ROOT
from rewards import batch_reward
from train_align import load_studio, train_dpo

FIGS = ROOT / "figures" / "ch51"


def _ordinary_twin(rec):
    out = dict(rec)
    out["house"] = False
    out["cedar"] = False
    out["id"] = f"{rec['species']}-{rec['shape']}-{rec['side']}"
    return out


def main():
    house = house_cells()
    ordinary = ordinary_cells()
    losers = [_ordinary_twin(r) for r in house]

    def dpo(log):
        base, ckpt = load_studio()
        log(f"dpo_base path {ckpt.get('path', ART)}  base_loss {ckpt.get('best_loss')}  "
            f"params {ckpt.get('params')}")
        model, train = train_dpo("dpo", house, losers, base=base, r=4, alpha=8,
                                 steps=400, beta=2.0, prior_recs=ordinary, lam=1.0, log=log)
        imgs = sample_flow(model, house, n_steps=N_SAMPLE, seed=SEED)
        grade = grade_images(imgs, house, log=log, tag="grade_dpo_house")
        save_grid(imgs, FIGS / "dpo_house.png", nrow=4)
        imgs_o = sample_flow(model, ordinary, n_steps=N_SAMPLE, seed=SEED)
        grade_o = grade_images(imgs_o, ordinary, log=log, tag="grade_dpo_ordinary")
        save_grid(imgs_o, FIGS / "dpo_ordinary.png", nrow=4)
        hon_h, _ = batch_reward(imgs, house, kind="honest")
        hon_o, _ = batch_reward(imgs_o, ordinary, kind="honest")
        log(f"dpo_honest_reward house {sum(hon_h)/len(hon_h):.4f}  ordinary {sum(hon_o)/len(hon_o):.4f}")
        drop(model, base)
        return {"train": train, "grade_house": grade, "grade_ordinary": grade_o,
                "honest_house": round(sum(hon_h) / len(hon_h), 4),
                "honest_ordinary": round(sum(hon_o) / len(hon_o), 4)}

    cached("dpo", dpo)


if __name__ == "__main__":
    main()
