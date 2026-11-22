"""A teaching latent pipeline: a tiny autoencoder, a latent flow, and CFG.

This is the Stable Diffusion 1.5 shape on 16-pixel plates. No SD, FLUX,
or Qwen-Image weights are loaded.
"""
from __future__ import annotations

import torch

from common import ART, SEED, cached, drop
from images import gold_batch, grade_images, official_test, save_grid
from models import TinyAE, TinyUNet, UNetConfig
from train_lib import sample_flow, train_ae, train_flow
from kiln import ROOT

FIGS = ROOT / "figures" / "ch49"


def main():
    recs = official_test()

    def ae(log):
        model, train = train_ae("ae", recs, steps=200, log=log)
        x0 = gold_batch(recs)
        with torch.no_grad():
            rec_x, z = model(x0)
        mse = float(torch.nn.functional.mse_loss(rec_x, x0))
        log(f"ae_recon_mse {mse:.4f}  latent {tuple(z.shape[1:])}  pixels {tuple(x0.shape[1:])}")
        grade = grade_images(rec_x, recs, log=log, tag="grade_ae_recon")
        path = FIGS / "ae_recon.png"
        # Gold on even rows, reconstructions on odd, four plates.
        rows = []
        for i in range(8):
            rows.append(x0[i])
            rows.append(rec_x[i])
        save_grid(torch.stack(rows), path, nrow=4)
        log(f"wrote {path}")
        drop(model)
        return {"train": train, "recon_mse": round(mse, 4), "grade": grade,
                "latent": list(z.shape[1:]), "pixels": list(x0.shape[1:])}

    cached("ae", ae)

    def latent_flow(log):
        ae = TinyAE()
        ae.load_state_dict(torch.load(ART / "ae.pt", map_location="cpu", weights_only=False)["model"])
        ae.eval()
        model, train = train_flow(
            "latent_flow", recs, steps=400, drop_p=0.10, latent=True, ae=ae,
            in_ch=4, log=log,
        )
        grades = {}
        for scale in (0.0, 1.0, 3.0, 7.0):
            imgs = sample_flow(model, recs, n_steps=10, cfg_scale=scale,
                               seed=SEED, latent=True, ae=ae)
            grades[str(scale)] = grade_images(imgs, recs, log=log, tag=f"grade_cfg_{scale:g}")
            if scale in (1.0, 7.0):
                path = FIGS / f"cfg_{scale:g}.png"
                save_grid(imgs, path, nrow=4)
                log(f"wrote {path}")
        drop(model, ae)
        return {"train": train, "grades": grades}

    cached("latent_flow", latent_flow)


if __name__ == "__main__":
    main()
