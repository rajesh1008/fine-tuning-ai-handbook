"""Contrasts and envelopes that sit beside the official DDPM and flow runs.

An epsilon-parameterized DDPM, a latent Diffusion Transformer, a gold-plate
sanity check, and formula VRAM envelopes for published model sizes. No
production weights are loaded.
"""
from __future__ import annotations

import torch

from common import ART, SEED, T_STEPS, cached, drop
from images import gold_batch, grade_images, official_test, save_grid
from kiln import ROOT
from kiln.vram import Model, estimate
from models import DDPM, TinyAE, TinyDiT, TinyUNet, UNetConfig
from train_lib import sample_ddpm, sample_flow, train_ddpm, train_flow

FIGS = ROOT / "figures" / "ch49"


def main():
    recs = official_test()

    def recipe(log):
        from models import DDPM
        ddpm = DDPM(T_STEPS)
        ab = {int(t): round(float(ddpm.alphabar[t]), 4 if t < T_STEPS else 6)
              for t in (0, 10, 20, 30, T_STEPS)}
        # alphabar_T already printed to six decimals in params; keep that precision.
        ab[T_STEPS] = round(float(ddpm.alphabar[T_STEPS]), 6)
        out = {
            "seed": SEED, "size": 16, "T": T_STEPS, "batch": 16,
            "lr": "3e-3", "betas": "(0.9, 0.95)", "weight_decay": 0.05,
            "warmup_frac": 0.10, "drop_p": 0.10, "cfg_scales": [0.0, 1.0, 3.0, 7.0],
            "ch": 16, "time_dim": 32, "n_block": 1,
            "n_prompt": 16, "n_embed": 17, "null_token": "none",
            "cream_thr": 0.45, "cost_cap_usd": 0.40,
            "alphabar": ab,
        }
        log(f"recipe seed {SEED}  size 16  T {T_STEPS}  batch 16  lr 3e-3  "
            f"betas (0.9, 0.95)  weight_decay 0.05  warmup_frac 0.10")
        log(f"recipe drop_p 0.10  ch 16  time_dim 32  n_block 1  "
            f"n_prompt 16  n_embed 17  null none  cream_thr 0.45  cost_cap_usd 0.40")
        log(f"recipe alphabar_0 {ab[0]:.4f}  alphabar_10 {ab[10]:.4f}  "
            f"alphabar_20 {ab[20]:.4f}  alphabar_30 {ab[30]:.4f}  alphabar_T {ab[T_STEPS]:.6f}")
        return out

    cached("recipe", recipe)


    def gold(log):
        imgs = gold_batch(recs)
        grade = grade_images(imgs, recs, log=log, tag="grade_gold")
        path = FIGS / "gold_plates.png"
        save_grid(imgs, path, nrow=4)
        log(f"wrote {path}")
        return grade

    cached("gold", gold)

    def extra_params(log):
        unet = TinyUNet()
        unet_lat = TinyUNet(UNetConfig(in_ch=4))
        ae = TinyAE()
        dit = TinyDiT()
        out = {
            "unet": unet.n_params(),
            "unet_latent": unet_lat.n_params(),
            "ae": ae.n_params(),
            "dit": dit.n_params(),
        }
        for k, v in out.items():
            log(f"params_{k} {v}")
        drop(unet, unet_lat, ae, dit)
        return out

    cached("extra_params", extra_params)

    def ddpm_eps(log):
        model, train = train_ddpm("ddpm_eps", recs, steps=400, target="eps", log=log)
        ddpm = DDPM(T_STEPS)
        imgs = sample_ddpm(model, recs, ddpm, pred_is_x0=False, seed=SEED)
        grade = grade_images(imgs, recs, log=log, tag="grade_ddpm_eps")
        path = FIGS / "ddpm_eps_samples.png"
        save_grid(imgs, path, nrow=4)
        log(f"wrote {path}")
        drop(model)
        return {"train": train, "grade": grade}

    cached("ddpm_eps", ddpm_eps)

    def dit_flow(log):
        ae = TinyAE()
        ae.load_state_dict(torch.load(ART / "ae.pt", map_location="cpu", weights_only=False)["model"])
        ae.eval()
        model = TinyDiT()
        model, train = train_flow(
            "dit_flow", recs, model=model, steps=400, drop_p=0.10,
            latent=True, ae=ae, in_ch=4, log=log,
        )
        imgs = sample_flow(model, recs, n_steps=10, cfg_scale=1.0,
                           seed=SEED, latent=True, ae=ae)
        grade = grade_images(imgs, recs, log=log, tag="grade_dit")
        path = FIGS / "dit_samples.png"
        save_grid(imgs, path, nrow=4)
        log(f"wrote {path}")
        drop(model, ae)
        return {"train": train, "grade": grade, "params": TinyDiT().n_params()}

    cached("dit_flow", dit_flow)

    def vram(log):
        # Transformer-shaped envelopes on published parameter counts, not
        # measured device memory. Activations use a 1024-token latent grid
        # (a 32 x 32 latent, the size of a 256-pixel image under 8x compression).
        models = [
            Model("SD-1.5", 0.86e9, 16, 2048),
            Model("DiT-7B", 7.0e9, 32, 4096),
            Model("FLUX-12B", 12.0e9, 56, 4096),
        ]
        rows = []
        for m in models:
            for method in ("full", "lora", "qlora"):
                est = estimate(m, method=method, seq=1024, batch=1, checkpointing=True)
                row = {"name": m.name, "params": m.params, "method": method,
                       "kind": "vram", "total_gb": round(est["total"], 2),
                       "weights_gb": round(est["weights"], 2),
                       "opt_gb": round(est["optimiser"], 2),
                       "act_gb": round(est["activations"], 2)}
                rows.append(row)
                log(f"vram {m.name} {method} params {int(m.params)}  "
                    f"total_gb {row['total_gb']:.2f}  "
                    f"weights_gb {row['weights_gb']:.2f}  opt_gb {row['opt_gb']:.2f}  "
                    f"act_gb {row['act_gb']:.2f}  seq 1024  formula")
        return rows

    cached("vram", vram)


if __name__ == "__main__":
    main()
