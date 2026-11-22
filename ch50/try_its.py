"""Rank, prior-weight, and slider try-its beside the official DreamBooth run."""
from __future__ import annotations

from common import ART, N_SAMPLE, SEED, cached, drop
from kiln import ROOT
from plates import cedar_cells, grade_images, ordinary_cells, save_grid
from train_lib import load_base, sample_flow, train_lora

FIGS = ROOT / "figures" / "ch50"


def _prior():
    return [r for r in ordinary_cells() if r["species"] == "canine"]


def main():
    subject = cedar_cells()
    prior = _prior()

    def rank8(log):
        base_m, _ = load_base()
        model, train = train_lora("db_r8", subject, prior_recs=prior, lam=1.0,
                                  base=base_m, r=8, alpha=16, steps=800, log=log)
        imgs_s = sample_flow(model, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_s = grade_images(imgs_s, subject, log=log, tag="grade_r8_subject")
        imgs_p = sample_flow(model, prior, n_steps=N_SAMPLE, seed=SEED)
        grade_p = grade_images(imgs_p, prior, log=log, tag="grade_r8_prior")
        save_grid(imgs_s, FIGS / "db_r8_subject.png", nrow=4)
        drop(model, base_m)
        return {"train": train, "grade_subject": grade_s, "grade_prior": grade_p}

    cached("rank8", rank8)

    def lam_half(log):
        base_m, _ = load_base()
        model, train = train_lora("db_lam05", subject, prior_recs=prior, lam=0.5,
                                  base=base_m, r=4, alpha=8, steps=800, log=log)
        imgs_s = sample_flow(model, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_s = grade_images(imgs_s, subject, log=log, tag="grade_lam05_subject")
        imgs_p = sample_flow(model, prior, n_steps=N_SAMPLE, seed=SEED)
        grade_p = grade_images(imgs_p, prior, log=log, tag="grade_lam05_prior")
        drop(model, base_m)
        return {"train": train, "grade_subject": grade_s, "grade_prior": grade_p}

    cached("lam_half", lam_half)


if __name__ == "__main__":
    main()
