"""Figures and scoreboard rows for Chapter 49. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from kiln.plots import HATCH, PALETTE, STYLES, fig, save

from common import cached, results
from kiln.scoreboard import Scoreboard


def _g(key, *fields):
    r = results()[key]["value"]
    for f in fields:
        r = r[f]
    return r


def main():
    def run(log):
        # 1. Official DDPM slot rates
        f, ax = fig(6, 3.6)
        slots = ["species", "shape", "side", "exact"]
        vals = [_g("ddpm", "grade", s) for s in slots]
        ax.bar(slots, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("accuracy")
        ax.set_title("Pixel-judge rates of the official x0 DDPM")
        p = save(f, 49, "ddpm_slots")
        log(f"wrote {p}")

        # 2. Honest sampler vs injected epsilon formula, same weights
        f, ax = fig(6, 3.6)
        names = ["species", "shape", "side", "exact"]
        x = range(len(names))
        w = 0.35
        hon = [_g("ddpm", "grade", s) for s in names]
        inj = [_g("inject", "grade", s) for s in names]
        ax.bar([i - w / 2 for i in x], hon, w, label="x0 posterior",
               color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], inj, w, label="epsilon formula (injected)",
               color=PALETTE[3], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_xticks(list(x), names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("accuracy")
        ax.set_title("Same x0 weights, two reverse formulae")
        ax.legend(frameon=False)
        p = save(f, 49, "inject_vs_honest")
        log(f"wrote {p}")

        # 3. Training loss: x0 DDPM, epsilon DDPM, flow
        f, ax = fig(6, 3.6)
        for i, (key, lab) in enumerate((
            ("ddpm", "x0 DDPM"),
            ("ddpm_eps", "epsilon DDPM"),
            ("flow", "pixel flow"),
            ("latent_flow", "latent flow"),
        )):
            hist = _g(key, "train", "hist")
            st = STYLES[i % len(STYLES)]
            ax.plot([h["step"] for h in hist], [h["loss"] for h in hist],
                    label=lab, color=st["color"], ls=st["ls"], marker=st["marker"],
                    markevery=max(1, len(hist) // 6))
        ax.set_xlabel("training step")
        ax.set_ylabel("training loss")
        ax.set_title("Training loss of the four official generators")
        ax.legend(frameon=False)
        p = save(f, 49, "loss_curves")
        log(f"wrote {p}")

        # 4. Flow exact vs number of Euler steps
        f, ax = fig(6, 3.6)
        steps = [5, 10, 20, 40]
        exact = [_g("flow", "grades", str(s), "exact") for s in steps]
        ax.plot(steps, exact, color=PALETTE[0], ls="-", marker="o")
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("Euler steps")
        ax.set_ylabel("exact match")
        ax.set_title("Pixel-flow exact match against Euler steps")
        p = save(f, 49, "flow_steps")
        log(f"wrote {p}")

        # 5. CFG sweep on the latent flow
        f, ax = fig(6, 3.6)
        scales = [0.0, 1.0, 3.0, 7.0]
        exact = [_g("latent_flow", "grades", str(s), "exact") for s in scales]
        ax.plot(scales, exact, color=PALETTE[1], ls="--", marker="s")
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("classifier-free guidance scale")
        ax.set_ylabel("exact match")
        ax.set_title("Latent-flow exact match against CFG scale")
        p = save(f, 49, "cfg_sweep")
        log(f"wrote {p}")

        # 6. Recipe exact-match comparison
        f, ax = fig(6.4, 3.6)
        labels = ["gold", "x0 DDPM", "injected", "eps DDPM",
                  "flow @10", "AE recon", "latent CFG 1", "latent CFG 7", "DiT @10"]
        vals = [
            _g("gold", "exact"),
            _g("ddpm", "grade", "exact"),
            _g("inject", "grade", "exact"),
            _g("ddpm_eps", "grade", "exact"),
            _g("flow", "grades", "10", "exact"),
            _g("ae", "grade", "exact"),
            _g("latent_flow", "grades", "1.0", "exact"),
            _g("latent_flow", "grades", "7.0", "exact"),
            _g("dit_flow", "grade", "exact"),
        ]
        bars = ax.bar(labels, vals, color=PALETTE[2], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylabel("exact match")
        ax.set_title("Exact match of every Chapter 49 recipe")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7)
        p = save(f, 49, "exact_recipes")
        log(f"wrote {p}")

        # 7. Trainable parameters
        f, ax = fig(6, 3.6)
        names = ["pixel UNet", "latent UNet", "autoencoder", "DiT"]
        pvals = [
            _g("params", "params"),
            _g("extra_params", "unet_latent"),
            _g("extra_params", "ae"),
            _g("extra_params", "dit"),
        ]
        bars = ax.bar(names, pvals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylabel("parameters")
        ax.set_title("Trainable parameters of the teaching models")
        for b, v in zip(bars, pvals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}",
                    ha="center", va="bottom", fontsize=8)
        p = save(f, 49, "params")
        log(f"wrote {p}")

        # 8. Autoencoder reconstruction loss vs wall
        f, ax = fig(6, 3.6)
        hist = _g("ae", "train", "hist")
        ax.plot([h["step"] for h in hist], [h["loss"] for h in hist],
                color=PALETTE[2], ls=":", marker="^")
        ax.set_xlabel("training step")
        ax.set_ylabel("reconstruction MSE")
        ax.set_title("Tiny autoencoder reconstruction loss")
        p = save(f, 49, "ae_loss")
        log(f"wrote {p}")

        # 9. Misleading loss: honest and injected share a checkpoint
        f, ax = fig(6, 3.6)
        labs = ["x0 DDPM\n(honest sample)", "x0 DDPM\n(injected sample)"]
        losses = [_g("ddpm", "train", "best_loss"), _g("inject", "best_loss")]
        exacts = [_g("ddpm", "grade", "exact"), _g("inject", "grade", "exact")]
        ax.bar([0, 1], losses, color=PALETTE[1], hatch=HATCH[2], edgecolor="#14283c")
        ax.set_xticks([0, 1], labs)
        ax.set_ylabel("best training loss")
        ax.set_title("Training loss is identical; exact match is not")
        for i, (loss, ex) in enumerate(zip(losses, exacts)):
            ax.text(i, loss, f"exact {ex:.2f}", ha="center", va="bottom", fontsize=8)
        p = save(f, 49, "misleading_loss")
        log(f"wrote {p}")

        # 10. Hosted agreement
        f, ax = fig(6, 3.6)
        names = ["schema grounded", "agree with inventory", "agree, no inventory"]
        hvals = [_g("hosted", "schema_grounded"), _g("hosted", "agree_inv"),
                 _g("hosted", "agree_noinv")]
        ax.bar(names, hvals, color=PALETTE[4], hatch=HATCH[3], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("fraction")
        ax.set_title("Hosted audit of the official DDPM plates")
        p = save(f, 49, "hosted_agree")
        log(f"wrote {p}")

        # 11. Formula VRAM envelopes
        f, ax = fig(6.4, 3.6)
        vrows = _g("vram")
        methods = ["full", "lora", "qlora"]
        x = range(len(methods))
        w = 0.25
        for i, name in enumerate(("SD-1.5", "DiT-7B", "FLUX-12B")):
            vals = [next(r["total_gb"] for r in vrows if r["name"] == name and r["method"] == m)
                    for m in methods]
            ax.bar([j + (i - 1) * w for j in x], vals, w, label=name,
                   color=PALETTE[i], hatch=HATCH[i], edgecolor="#14283c")
        ax.set_xticks(list(x), methods)
        ax.set_ylabel("estimated GPU memory (GB)")
        ax.set_title("Formula VRAM envelopes, 1024 latent tokens, not measured")
        ax.legend(frameon=False)
        p = save(f, 49, "vram_formula")
        log(f"wrote {p}")

        # 12. Wall-clock of the official training runs
        f, ax = fig(6, 3.6)
        labs = ["x0 DDPM", "eps DDPM", "pixel flow", "autoencoder", "latent flow", "DiT flow"]
        keys = [
            ("ddpm", "train", "wall_s"),
            ("ddpm_eps", "train", "wall_s"),
            ("flow", "train", "wall_s"),
            ("ae", "train", "wall_s"),
            ("latent_flow", "train", "wall_s"),
            ("dit_flow", "train", "wall_s"),
        ]
        walls = [_g(*k) for k in keys]
        ax.bar(labs, walls, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("wall time (s)")
        ax.set_title("CPU wall time of the official training runs")
        p = save(f, 49, "wall")
        log(f"wrote {p}")

        rows = [
            (49, "params_unet", _g("params", "params"), "params", "pixel TinyUNet, ch=16"),
            (49, "params_unet_latent", _g("extra_params", "unet_latent"), "params", "in_ch=4"),
            (49, "params_ae", _g("extra_params", "ae"), "params", "4x spatial compression"),
            (49, "params_dit", _g("extra_params", "dit"), "params", "two-block 4x4 latent DiT"),
            (49, "T_steps", _g("params", "T"), "steps", "cosine schedule"),
            (49, "gold_exact", _g("gold", "exact"), "acc", "pixel judge on the painted plates"),
            (49, "ddpm_exact", _g("ddpm", "grade", "exact"), "acc", "x0 parameterization, 40 reverse steps"),
            (49, "ddpm_species", _g("ddpm", "grade", "species"), "acc", ""),
            (49, "ddpm_shape", _g("ddpm", "grade", "shape"), "acc", ""),
            (49, "ddpm_side", _g("ddpm", "grade", "side"), "acc", ""),
            (49, "ddpm_best_loss", _g("ddpm", "train", "best_loss"), "loss", "x0 target"),
            (49, "ddpm_wall_s", _g("ddpm", "train", "wall_s"), "s", "CPU, two threads"),
            (49, "inject_exact", _g("inject", "grade", "exact"), "acc",
             "same x0 weights, epsilon reverse formula"),
            (49, "inject_species", _g("inject", "grade", "species"), "acc", ""),
            (49, "inject_best_loss", _g("inject", "best_loss"), "loss",
             "identical to the honest x0 DDPM checkpoint"),
            (49, "eps_exact", _g("ddpm_eps", "grade", "exact"), "acc",
             "epsilon-parameterized DDPM, 400 steps"),
            (49, "eps_best_loss", _g("ddpm_eps", "train", "best_loss"), "loss", ""),
            (49, "flow_exact_5", _g("flow", "grades", "5", "exact"), "acc", "pixel flow, 5 Euler steps"),
            (49, "flow_exact_10", _g("flow", "grades", "10", "exact"), "acc", ""),
            (49, "flow_exact_40", _g("flow", "grades", "40", "exact"), "acc", ""),
            (49, "flow_best_loss", _g("flow", "train", "best_loss"), "loss", ""),
            (49, "ae_recon_mse", _g("ae", "recon_mse"), "mse", "16 official plates"),
            (49, "ae_recon_exact", _g("ae", "grade", "exact"), "acc", "pixel judge on reconstructions"),
            (49, "cfg_0_exact", _g("latent_flow", "grades", "0.0", "exact"), "acc", "unconditional"),
            (49, "cfg_1_exact", _g("latent_flow", "grades", "1.0", "exact"), "acc", "no extra guidance"),
            (49, "cfg_3_exact", _g("latent_flow", "grades", "3.0", "exact"), "acc", ""),
            (49, "cfg_7_exact", _g("latent_flow", "grades", "7.0", "exact"), "acc", ""),
            (49, "dit_exact", _g("dit_flow", "grade", "exact"), "acc", "latent DiT flow, 10 Euler steps"),
            (49, "hosted_agree", _g("hosted", "agree_inv"), "frac", "hosted audit given the prompt"),
            (49, "hosted_agree_noinv", _g("hosted", "agree_noinv"), "frac", ""),
            (49, "hosted_cost_usd", _g("hosted", "cost_usd"), "USD",
             "recorded ticks; zero if the API returned no billed-tick field"),
            (49, "vram_sd15_full_gb", next(r["total_gb"] for r in _g("vram")
                                           if r["name"] == "SD-1.5" and r["method"] == "full"),
             "GB", "formula, 1024-token latent, not measured"),
            (49, "vram_flux_full_gb", next(r["total_gb"] for r in _g("vram")
                                           if r["name"] == "FLUX-12B" and r["method"] == "full"),
             "GB", "formula, 1024-token latent, not measured"),
        ]
        with open("/tmp/book2-score.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for ch, metric, value, unit, note in rows:
                sb.record(ch, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return {"n_plots": 12, "n_rows": len(rows)}

    cached("report", run)


if __name__ == "__main__":
    main()
