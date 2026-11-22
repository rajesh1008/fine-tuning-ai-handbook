"""Train a pixel-space DDPM and a flow model on the official 16-plate set.

The official DDPM predicts the clean plate (x0 parameterization). The
injected failure keeps those weights and plugs the prediction into the
noise-prediction reverse formula. No production diffusion weights are loaded.
"""
from __future__ import annotations

import torch

from common import ART, SEED, T_STEPS, cached, drop
from images import gold_batch, grade_images, official_test, save_grid, to_uint8
from models import DDPM, TinyUNet
from train_lib import sample_ddpm, sample_flow, train_ddpm, train_flow
from kiln import ROOT

FIGS = ROOT / "figures" / "ch49"


def _params(log):
    unet = TinyUNet()
    ddpm = DDPM(T_STEPS)
    log(f"params_unet {unet.n_params()}  T {ddpm.T}  size 16  n_class 16")
    log(f"alphabar_0 {ddpm.alphabar[0].item():.4f}  alphabar_T {ddpm.alphabar[T_STEPS].item():.6f}")
    drop(unet)
    return {"params": TinyUNet().n_params(), "T": T_STEPS,
            "ab0": round(float(DDPM(T_STEPS).alphabar[0]), 4),
            "abT": round(float(DDPM(T_STEPS).alphabar[T_STEPS]), 6)}


def _forward_grid(log):
    recs = official_test()
    x0 = gold_batch(recs[:8])
    ddpm = DDPM(T_STEPS)
    cols = []
    ts = [0, 10, 20, 30, 40]
    g = torch.Generator().manual_seed(SEED)
    noise = torch.randn(x0.shape, generator=g)
    for tval in ts:
        if tval == 0:
            xt = x0
        else:
            t = torch.full((len(x0),), tval, dtype=torch.long)
            xt, _ = ddpm.q_sample(x0, t, noise=noise)
        cols.append(xt)
    # Interleave by image: for each of 8 plates, 5 noise levels.
    rows = []
    for i in range(len(x0)):
        for c in cols:
            rows.append(c[i])
    grid = torch.stack(rows)
    path = FIGS / "noise_steps.png"
    save_grid(grid, path, nrow=5)
    log(f"wrote {path}  rows 8  cols {ts}")
    return {"path": str(path), "ts": ts, "n": 8}


def main():
    recs = official_test()
    cached("params", _params)
    cached("forward_grid", _forward_grid)

    def ddpm_train(log):
        model, train = train_ddpm("ddpm", recs, steps=600, target="x0", log=log)
        ddpm = DDPM(T_STEPS)
        imgs = sample_ddpm(model, recs, ddpm, pred_is_x0=True, seed=SEED)
        grade = grade_images(imgs, recs, log=log, tag="grade_ddpm")
        path = FIGS / "ddpm_samples.png"
        save_grid(imgs, path, nrow=4)
        log(f"wrote {path}")
        # Reverse trajectory for the first four plates, at five checkpoints.
        model.eval()
        sub = recs[:4]
        x = torch.randn(4, 3, 16, 16, generator=torch.Generator().manual_seed(SEED))
        cond = torch.tensor([__import__("common").prompt_id(__import__("common").caption(r)) for r in sub])
        snaps = {40: x.clone()}
        for tval in range(T_STEPS, 0, -1):
            tt = torch.full((4,), tval, dtype=torch.long)
            pred = model(x, tt, cond)
            x, _ = ddpm.step(x, tt, pred, pred_is_x0=True)
            if tval - 1 in (30, 20, 10, 0):
                snaps[tval - 1] = x.clone()
        rows = []
        for i in range(4):
            for tval in (40, 30, 20, 10, 0):
                rows.append(snaps[tval][i])
        rpath = FIGS / "reverse_steps.png"
        save_grid(torch.stack(rows), rpath, nrow=5)
        log(f"wrote {rpath}")
        drop(model)
        return {"train": train, "grade": grade}

    cached("ddpm", ddpm_train)

    def inject(log):
        # Reload the official DDPM and sample with the noise-prediction formula.
        ckpt = torch.load(ART / "ddpm.pt", map_location="cpu", weights_only=False)
        model = TinyUNet()
        model.load_state_dict(ckpt["model"])
        model.eval()
        ddpm = DDPM(T_STEPS)
        imgs = sample_ddpm(model, recs, ddpm, pred_is_x0=False, seed=SEED)
        grade = grade_images(imgs, recs, log=log, tag="grade_inject")
        path = FIGS / "inject_samples.png"
        save_grid(imgs, path, nrow=4)
        log(f"wrote {path}")
        log(f"inject_uses_same_weights  best_loss {ckpt['best_loss']}")
        drop(model)
        return {"grade": grade, "best_loss": ckpt["best_loss"], "params": ckpt["params"]}

    cached("inject", inject)

    def flow_train(log):
        model, train = train_flow("flow", recs, steps=400, log=log)
        grades = {}
        for ns in (5, 10, 20, 40):
            imgs = sample_flow(model, recs, n_steps=ns, seed=SEED)
            grades[str(ns)] = grade_images(imgs, recs, log=log, tag=f"grade_flow_{ns}")
            if ns == 10:
                path = FIGS / "flow_samples.png"
                save_grid(imgs, path, nrow=4)
                log(f"wrote {path}")
        drop(model)
        return {"train": train, "grades": grades}

    cached("flow", flow_train)


if __name__ == "__main__":
    main()
