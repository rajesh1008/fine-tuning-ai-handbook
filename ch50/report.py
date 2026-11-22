"""Figures and scoreboard rows for Chapter 50. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from kiln.plots import HATCH, PALETTE, STYLES, fig, save
from kiln.scoreboard import Scoreboard

from common import cached, results


def _g(key, *fields):
    r = results()[key]["value"]
    for f in fields:
        r = r[f]
    return r


def main():
    def run(log):
        # 1. Subject hit vs class collar, honest vs inject
        f, ax = fig(6.2, 3.6)
        labs = ["subject hit", "class collar", "class clean"]
        hon = [_g("dreambooth", "grade_subject", "subject_hit"),
               _g("dreambooth", "grade_prior", "class_collar"),
               _g("dreambooth", "grade_prior", "class_clean")]
        inj = [_g("inject", "grade_subject", "subject_hit"),
               _g("inject", "grade_prior", "class_collar"),
               _g("inject", "grade_prior", "class_clean")]
        x = range(len(labs))
        w = 0.35
        ax.bar([i - w / 2 for i in x], hon, w, label="DreamBooth with prior",
               color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], inj, w, label="no prior (injected)",
               color=PALETTE[3], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_xticks(list(x), labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.set_title("Prior preservation keeps the class free of Cedar's collar")
        ax.legend(frameon=False)
        p = save(f, 50, "prior_vs_inject")
        log(f"wrote {p}")

        # 2. Misleading loss
        f, ax = fig(6, 3.6)
        losses = [_g("dreambooth", "train", "best_loss"), _g("inject", "train", "best_loss")]
        collar = [_g("dreambooth", "grade_prior", "class_collar"),
                  _g("inject", "grade_prior", "class_collar")]
        ax.bar(["with prior", "no prior"], losses, color=PALETTE[1], hatch=HATCH[2],
               edgecolor="#14283c")
        ax.set_ylabel("best training loss")
        ax.set_title("Training loss does not reveal class collapse")
        for i, c in enumerate(collar):
            ax.text(i, losses[i], f"class collar {c:.2f}", ha="center", va="bottom", fontsize=8)
        p = save(f, 50, "misleading_loss")
        log(f"wrote {p}")

        # 3. Style strength sweep
        f, ax = fig(6, 3.6)
        scales = [0.0, 0.5, 1.0, 1.5, 2.0]
        house = [_g("strength", "grades", str(s), "house") for s in scales]
        exact = [_g("strength", "grades", str(s), "exact") for s in scales]
        ax.plot(scales, house, color=PALETTE[1], ls="--", marker="s", label="house rim")
        ax.plot(scales, exact, color=PALETTE[0], ls="-", marker="o", label="exact match")
        ax.set_ylim(0, 1.15)
        ax.set_xlabel("style LoRA scale")
        ax.set_ylabel("rate")
        ax.set_title("House-style LoRA strength sweep on four official plates")
        ax.legend(frameon=False)
        p = save(f, 50, "strength_curves")
        log(f"wrote {p}")

        # 4. Control follow
        f, ax = fig(6, 3.6)
        labs = ["matched side", "follows swapped control", "agrees with prompt"]
        vals = [_g("control", "grade_match", "side"),
                _g("control", "grade_follow", "side"),
                _g("control", "grade_vs_prompt", "side")]
        ax.bar(labs, vals, color=PALETTE[2], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=15)
        ax.set_ylabel("side accuracy")
        ax.set_title("Laterality ControlNet, matched and swapped maps")
        p = save(f, 50, "control_side")
        log(f"wrote {p}")

        # 5. Recipe exact / subject
        f, ax = fig(6.6, 3.6)
        labels = ["base ordinary", "base cedar prompt", "DB subject", "DB prior exact",
                  "inject subject", "style", "compose", "r=8 subject"]
        keys = [
            ("base", "grade", "exact"),
            ("base", "grade_cedar", "subject_hit"),
            ("dreambooth", "grade_subject", "subject_hit"),
            ("dreambooth", "grade_prior", "exact"),
            ("inject", "grade_subject", "subject_hit"),
            ("style", "grade", "exact"),
            ("compose", "grade", "exact"),
            ("rank8", "grade_subject", "subject_hit"),
        ]
        vals = [_g(*k) for k in keys]
        ax.bar(labels, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylabel("rate")
        ax.set_title("Official studio recipes, exact match or subject hit")
        p = save(f, 50, "recipes")
        log(f"wrote {p}")

        # 6. Trainable parameters
        f, ax = fig(6, 3.6)
        names = ["base UNet", "DB LoRA r=4", "style LoRA", "DB LoRA r=8", "control branch"]
        pvals = [
            _g("recipe", "params"),
            _g("dreambooth", "train", "trainable"),
            _g("style", "train", "trainable"),
            _g("rank8", "train", "trainable"),
            _g("control", "train", "params_control"),
        ]
        bars = ax.bar(names, pvals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("trainable parameters")
        ax.set_title("Trainable parameters of the official studio recipes")
        for b, v in zip(bars, pvals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
        p = save(f, 50, "params")
        log(f"wrote {p}")

        # 7. Hosted agreement
        f, ax = fig(6, 3.6)
        names = ["schema grounded", "agree with inventory", "agree, no inventory"]
        hvals = [_g("hosted", "schema_grounded"), _g("hosted", "agree_inv"),
                 _g("hosted", "agree_noinv")]
        ax.bar(names, hvals, color=PALETTE[4], hatch=HATCH[3], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("fraction")
        ax.set_title("Hosted audit of official DreamBooth plates")
        p = save(f, 50, "hosted_agree")
        log(f"wrote {p}")

        # 8. Walls
        f, ax = fig(6.4, 3.6)
        labs = ["base", "DreamBooth", "inject", "style", "compose", "control", "r=8"]
        keys = [("base", "train", "wall_s"), ("dreambooth", "train", "wall_s"),
                ("inject", "train", "wall_s"), ("style", "train", "wall_s"),
                ("compose", "train", "wall_s"), ("control", "train", "wall_s"),
                ("rank8", "train", "wall_s")]
        walls = [_g(*k) for k in keys]
        ax.bar(labs, walls, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylabel("wall time (s)")
        ax.set_title("CPU wall time of the official studio training runs")
        p = save(f, 50, "wall")
        log(f"wrote {p}")

        rows = [
            (50, "params_base", _g("recipe", "params"), "params", "pixel UNet, 41 prompt rows"),
            (50, "n_class", _g("recipe", "n_class"), "tokens", "null, ordinary, cedar, house, cedar-house"),
            (50, "gold_ordinary_exact", _g("gold", "ordinary", "exact"), "acc", ""),
            (50, "gold_cedar_exact", _g("gold", "cedar", "exact"), "acc", ""),
            (50, "base_exact", _g("base", "grade", "exact"), "acc", "ordinary plates"),
            (50, "base_cedar_hit", _g("base", "grade_cedar", "subject_hit"), "acc",
             "cedar prompts on the unadapted base"),
            (50, "db_subject_hit", _g("dreambooth", "grade_subject", "subject_hit"), "acc",
             "DreamBooth with prior, lambda 1.0"),
            (50, "db_subject_exact", _g("dreambooth", "grade_subject", "exact"), "acc", ""),
            (50, "db_class_collar", _g("dreambooth", "grade_prior", "class_collar"), "rate",
             "ordinary canine prompts after DreamBooth"),
            (50, "db_class_clean", _g("dreambooth", "grade_prior", "class_clean"), "rate", ""),
            (50, "db_best_loss", _g("dreambooth", "train", "best_loss"), "loss", ""),
            (50, "db_trainable", _g("dreambooth", "train", "trainable"), "params", "r=4"),
            (50, "inject_subject_hit", _g("inject", "grade_subject", "subject_hit"), "acc",
             "no class prior"),
            (50, "inject_class_collar", _g("inject", "grade_prior", "class_collar"), "rate",
             "class collapse"),
            (50, "inject_best_loss", _g("inject", "train", "best_loss"), "loss", ""),
            (50, "style_exact", _g("style", "grade", "exact"), "acc", "house LoRA at scale 1"),
            (50, "style_house", _g("style", "grade", "house"), "acc", ""),
            (50, "strength_2_exact", _g("strength", "grades", "2.0", "exact"), "acc",
             "style LoRA scale 2"),
            (50, "strength_2_house", _g("strength", "grades", "2.0", "house"), "acc", ""),
            (50, "compose_exact", _g("compose", "grade", "exact"), "acc", "joint cedar-house LoRA"),
            (50, "merged_subject_hit", _g("compose", "grade_merged_subject", "subject_hit"), "acc",
             "DreamBooth LoRA merged into the base"),
            (50, "ctrl_match_side", _g("control", "grade_match", "side"), "acc", ""),
            (50, "ctrl_follow_side", _g("control", "grade_follow", "side"), "acc",
             "swapped control map, graded on the control side"),
            (50, "ctrl_vs_prompt_side", _g("control", "grade_vs_prompt", "side"), "acc",
             "same swapped samples, graded on the prompt side"),
            (50, "ctrl_params", _g("control", "train", "params_control"), "params", ""),
            (50, "r8_subject_hit", _g("rank8", "grade_subject", "subject_hit"), "acc", ""),
            (50, "r8_class_collar", _g("rank8", "grade_prior", "class_collar"), "rate", ""),
            (50, "lam05_subject_hit", _g("lam_half", "grade_subject", "subject_hit"), "acc", ""),
            (50, "lam05_class_collar", _g("lam_half", "grade_prior", "class_collar"), "rate", ""),
            (50, "hosted_agree", _g("hosted", "agree_inv"), "frac", ""),
            (50, "hosted_agree_noinv", _g("hosted", "agree_noinv"), "frac", ""),
            (50, "hosted_cost_usd", _g("hosted", "cost_usd"), "USD",
             "recorded ticks; zero if the API returned no billed-tick field"),
        ]
        with open("/tmp/book2-score.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for ch, metric, value, unit, note in rows:
                sb.record(ch, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return {"n_plots": 8, "n_rows": len(rows)}

    cached("report", run)


if __name__ == "__main__":
    main()
