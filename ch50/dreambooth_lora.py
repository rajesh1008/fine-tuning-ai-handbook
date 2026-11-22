"""Train the studio base and a DreamBooth LoRA for Cedar, with and without a prior."""
from __future__ import annotations

from ch49_compat import TinyUNet, UNetConfig
from common import ART, N_SAMPLE, SEED, T_STEPS, cached, drop
from kiln import ROOT
from plates import (PROMPT_VOCAB, cedar_cells, gold_batch, grade_images,
                    ordinary_cells, save_grid)
from train_lib import load_base, load_lora, make_unet, sample_flow, train_flow, train_lora

FIGS = ROOT / "figures" / "ch50"


def _prior():
    return [r for r in ordinary_cells() if r["species"] == "canine"]


def main():
    ordinary = ordinary_cells()
    subject = cedar_cells()
    prior = _prior()

    def recipe(log):
        unet = make_unet()
        log(f"recipe seed {SEED}  size 16  T {T_STEPS}  n_class {len(PROMPT_VOCAB)}  "
            f"params {unet.n_params()}  subject {len(subject)}  prior {len(prior)}  "
            f"ordinary {len(ordinary)}")
        log("recipe r 4  alpha 8  lam 1.0  drop_p 0.00  batch_lora 8  lr 3e-3  "
            "lora_steps 800  n_sample 20  prior_mode distill  stamps 2")
        drop(unet)
        return {"params": make_unet().n_params(), "n_class": len(PROMPT_VOCAB),
                "n_subject": len(subject), "n_prior": len(prior), "n_ordinary": len(ordinary),
                "r": 4, "alpha": 8, "lam": 1.0}

    cached("recipe", recipe)

    def gold(log):
        g1 = grade_images(gold_batch(ordinary), ordinary, log=log, tag="grade_gold_ordinary")
        g2 = grade_images(gold_batch(subject), subject, log=log, tag="grade_gold_cedar")
        save_grid(gold_batch(subject), FIGS / "gold_cedar.png", nrow=4)
        save_grid(gold_batch(prior), FIGS / "gold_prior.png", nrow=4)
        log("wrote gold_cedar.png gold_prior.png")
        return {"ordinary": g1, "cedar": g2}

    cached("gold", gold)

    def base(log):
        path = ART / "base.pt"
        if path.exists():
            model, ckpt = load_base(path)
            train = {"path": str(path), "best_loss": ckpt.get("best_loss"),
                     "steps": ckpt.get("steps"), "wall_s": ckpt.get("wall_s"),
                     "params": ckpt.get("params"), "hist": []}
            log(f"base saved {path}  best_loss {train['best_loss']}  steps {train['steps']}  "
                f"wall_s {train['wall_s']}  params {train['params']}")
        else:
            model, train = train_flow("base", ordinary, steps=400, log=log)
        imgs = sample_flow(model, ordinary, n_steps=N_SAMPLE, seed=SEED)
        grade = grade_images(imgs, ordinary, log=log, tag="grade_base")
        save_grid(imgs, FIGS / "base_samples.png", nrow=4)
        # Base should not invent Cedar's collar on a cedar prompt either.
        imgs_c = sample_flow(model, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_c = grade_images(imgs_c, subject, log=log, tag="grade_base_cedar")
        save_grid(imgs_c, FIGS / "base_cedar_prompts.png", nrow=4)
        drop(model)
        return {"train": train, "grade": grade, "grade_cedar": grade_c}

    cached("base", base)

    def dreambooth(log):
        base_m, _ = load_base()
        model, train = train_lora("dreambooth", subject, prior_recs=prior, lam=1.0,
                                  base=base_m, r=4, alpha=8, steps=800, log=log)
        imgs_s = sample_flow(model, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_s = grade_images(imgs_s, subject, log=log, tag="grade_db_subject")
        save_grid(imgs_s, FIGS / "db_subject.png", nrow=4)
        imgs_p = sample_flow(model, prior, n_steps=N_SAMPLE, seed=SEED)
        grade_p = grade_images(imgs_p, prior, log=log, tag="grade_db_prior")
        save_grid(imgs_p, FIGS / "db_prior.png", nrow=4)
        drop(model, base_m)
        return {"train": train, "grade_subject": grade_s, "grade_prior": grade_p}

    cached("dreambooth", dreambooth)

    def inject(log):
        # Same subject images, no class prior: the classic collapse.
        base_m, _ = load_base()
        model, train = train_lora("db_inject", subject, prior_recs=None, lam=0.0,
                                  base=base_m, r=4, alpha=8, steps=800, log=log)
        imgs_s = sample_flow(model, subject, n_steps=N_SAMPLE, seed=SEED)
        grade_s = grade_images(imgs_s, subject, log=log, tag="grade_inj_subject")
        save_grid(imgs_s, FIGS / "inject_subject.png", nrow=4)
        imgs_p = sample_flow(model, prior, n_steps=N_SAMPLE, seed=SEED)
        grade_p = grade_images(imgs_p, prior, log=log, tag="grade_inj_prior")
        save_grid(imgs_p, FIGS / "inject_prior.png", nrow=4)
        log(f"inject_no_prior  best_loss {train['best_loss']}  "
            f"honest_best_loss will be compared from dreambooth")
        drop(model, base_m)
        return {"train": train, "grade_subject": grade_s, "grade_prior": grade_p}

    cached("inject", inject)


if __name__ == "__main__":
    main()
