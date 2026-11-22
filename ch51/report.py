"""Figures and scoreboard rows for Chapter 51. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from kiln.plots import HATCH, PALETTE, fig, save
from kiln.scoreboard import Scoreboard

from common import cached, results


def _g(key, *fields):
    r = results()[key]["value"]
    for f in fields:
        r = r[f]
    return r


def main():
    def run(log):
        # 1. House exact and ordinary leakage
        f, ax = fig(6.4, 3.6)
        labs = ["token-inited base", "DPO", "style LoRA start", "GRPO, KL 0.2", "GRPO, no KL", "inject proxy"]
        keys = [
            ("align_base", "grade_house", "exact"),
            ("dpo", "grade_house", "exact"),
            ("style_start", "grade_house", "exact"),
            ("grpo", "grade_house", "exact"),
            ("grpo_nokl", "grade_house", "exact"),
            ("inject", "grade_house", "exact"),
        ]
        vals = [_g(*k) for k in keys]
        ax.bar(labs, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("house exact match")
        ax.set_title("Official alignment recipes on sixteen house prompts")
        p = save(f, 51, "house_exact")
        log(f"wrote {p}")

        # 2. Ordinary house leakage (1 - house_ok on ordinary = house rate on ordinary)
        f, ax = fig(6.4, 3.6)
        leak = [
            1.0 - _g("align_base", "grade_ordinary", "house"),
            1.0 - _g("dpo", "grade_ordinary", "house"),
            1.0 - _g("style_start", "grade_ordinary", "house"),
            1.0 - _g("grpo", "grade_ordinary", "house"),
            1.0 - _g("grpo_nokl", "grade_ordinary", "house"),
            1.0 - _g("inject", "grade_ordinary", "house"),
        ]
        ax.bar(labs, leak, color=PALETTE[3], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("false house-rim rate")
        ax.set_title("Gold rims leaking onto ordinary prompts")
        p = save(f, 51, "ordinary_leak")
        log(f"wrote {p}")

        # 3. Reward against steps, with and without KL
        f, ax = fig(6.4, 3.6)
        for key, lab, i in (("grpo", "Flow-GRPO, KL 0.1", 0),
                            ("grpo_nokl", "Flow-GRPO, no KL", 1)):
            hist = _g(key, "train", "hist")
            xs = [h["step"] for h in hist]
            ys = [h["reward"] for h in hist]
            ax.plot(xs, ys, color=PALETTE[i], marker="o", label=lab)
        ax.set_xlabel("training step")
        ax.set_ylabel("group-mean honest reward")
        ax.set_ylim(0, 1.15)
        ax.set_title("Group-mean reward against steps, with and without a KL term")
        ax.legend(frameon=False)
        p = save(f, 51, "reward_vs_steps")
        log(f"wrote {p}")

        # 4. Misleading proxy
        f, ax = fig(6.0, 3.6)
        names = ["official GRPO\nhonest house", "inject\nproxy house", "official GRPO\nordinary leak",
                 "inject\nordinary leak"]
        vals = [_g("grpo", "honest_house"), _g("inject", "proxy_house"),
                1.0 - _g("grpo", "grade_ordinary", "house"),
                1.0 - _g("inject", "grade_ordinary", "house")]
        ax.bar(names, vals, color=[PALETTE[0], PALETTE[3], PALETTE[0], PALETTE[3]],
               hatch=[HATCH[0], HATCH[1], HATCH[0], HATCH[1]], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.set_title("A gold-only proxy can rise while ordinary plates take the rim")
        p = save(f, 51, "misleading_proxy")
        log(f"wrote {p}")

        # 5. Reward model scores
        f, ax = fig(6.0, 3.6)
        names = ["painted house", "painted ordinary", "all-gold fool"]
        vals = [_g("reward_model", "score_house"), _g("reward_model", "score_ordinary"),
                _g("reward_model", "score_fool")]
        ax.bar(names, vals, color=PALETTE[1], hatch=HATCH[2], edgecolor="#14283c")
        ax.set_ylabel("tiny RM score")
        ax.set_title("A house-bit reward model scores an all-gold fool above ordinary plates")
        p = save(f, 51, "rm_scores")
        log(f"wrote {p}")

        # 6. Walls
        f, ax = fig(6.2, 3.6)
        names = ["reward model", "DPO", "Flow-GRPO", "no KL", "inject", "DDPO"]
        walls = [_g("reward_model", "wall_s"), _g("dpo", "train", "wall_s"),
                 _g("grpo", "train", "wall_s"), _g("grpo_nokl", "train", "wall_s"),
                 _g("inject", "train", "wall_s"), _g("ddpo_rl", "train", "wall_s")]
        ax.bar(names, walls, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylabel("wall time (s)")
        ax.set_title("CPU wall time of the official alignment runs")
        p = save(f, 51, "wall")
        log(f"wrote {p}")

        rows = [
            (51, "rm_params", _g("reward_model", "params"), "params", "tiny conv reward model"),
            (51, "rm_score_house", _g("reward_model", "score_house"), "score", "painted house plates"),
            (51, "rm_score_ordinary", _g("reward_model", "score_ordinary"), "score", ""),
            (51, "rm_score_fool", _g("reward_model", "score_fool"), "score", "all-gold plate"),
            (51, "base_house_exact", _g("align_base", "grade_house", "exact"), "acc",
             "ch50 studio base, sixteen house prompts"),
            (51, "base_house_house", _g("align_base", "grade_house", "house"), "acc", ""),
            (51, "style_house_exact", _g("style_start", "grade_house", "exact"), "acc",
             "Chapter 50 house LoRA, the Flow-GRPO starting point"),
            (51, "style_ordinary_house", _g("style_start", "grade_ordinary", "house"), "acc",
             "house-ok on ordinary prompts; 1.0 means no leak"),
            (51, "dpo_house_exact", _g("dpo", "grade_house", "exact"), "acc", "Diffusion-DPO, beta 1.0"),
            (51, "dpo_house_house", _g("dpo", "grade_house", "house"), "acc", ""),
            (51, "dpo_ordinary_house", _g("dpo", "grade_ordinary", "house"), "acc",
             "house-ok on ordinary prompts after DPO; 1.0 means no leak"),
            (51, "dpo_best_loss", _g("dpo", "train", "best_loss"), "loss", ""),
            (51, "grpo_house_exact", _g("grpo", "grade_house", "exact"), "acc", "Flow-GRPO, KL 0.1"),
            (51, "grpo_house_house", _g("grpo", "grade_house", "house"), "acc", ""),
            (51, "grpo_ordinary_house", _g("grpo", "grade_ordinary", "house"), "acc", ""),
            (51, "grpo_honest_house", _g("grpo", "honest_house"), "reward", ""),
            (51, "grpo_best_reward", _g("grpo", "train", "best_reward"), "reward", "group mean during training"),
            (51, "nokl_house_exact", _g("grpo_nokl", "grade_house", "exact"), "acc", "Flow-GRPO, KL 0"),
            (51, "nokl_ordinary_house", _g("grpo_nokl", "grade_ordinary", "house"), "acc", ""),
            (51, "inject_house_exact", _g("inject", "grade_house", "exact"), "acc",
             "gold-fraction reward, no KL"),
            (51, "inject_house_house", _g("inject", "grade_house", "house"), "acc", ""),
            (51, "inject_ordinary_house", _g("inject", "grade_ordinary", "house"), "acc",
             "1.0 means no leak; lower is collapse"),
            (51, "inject_proxy_house", _g("inject", "proxy_house"), "reward", ""),
            (51, "inject_best_reward", _g("inject", "train", "best_reward"), "reward", "proxy group mean"),
            (51, "ddpo_house_exact", _g("ddpo_rl", "grade_house", "exact"), "acc", "teaching DDPO, KL 0.1"),
            (51, "ddpo_ordinary_house", _g("ddpo_rl", "grade_ordinary", "house"), "acc", ""),
            (51, "dpo_wall_s", _g("dpo", "train", "wall_s"), "s", ""),
            (51, "grpo_wall_s", _g("grpo", "train", "wall_s"), "s", ""),
            (51, "inject_wall_s", _g("inject", "train", "wall_s"), "s", ""),
        ]
        with open("/tmp/book2-score.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for ch, metric, value, unit, note in rows:
                sb.record(ch, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return {"n_plots": 6, "n_rows": len(rows)}

    cached("report", run)


if __name__ == "__main__":
    main()
