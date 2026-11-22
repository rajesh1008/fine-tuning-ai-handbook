"""Figures for Chapter 41 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.scoreboard import Scoreboard  # noqa: E402
from common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch41"
FIG.mkdir(parents=True, exist_ok=True)
LOCK = "/tmp/book2-score.lock"

PAL = {
    "teal": "#1f8a7e", "orange": "#c96a00", "purple": "#7a5cc0",
    "green": "#3a8d3a", "rose": "#c4508a", "slate": "#5b7083", "navy": "#14283c",
}


def _save(fig, name):
    fig.tight_layout()
    path = FIG / name
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def plot_funnel(R):
    f = R["factory_gate_funnel"]
    labels = ["honest in", "honest kept", "mixed in", "mixed kept", "after majority"]
    vals = [f["honest_in"], f["honest_kept"], f["mixed_in"], f["mixed_kept"], f["majority_kept"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = [PAL["teal"], PAL["teal"], PAL["orange"], PAL["green"], PAL["rose"]]
    ax.bar(labels, vals, color=colors)
    ax.set_ylabel("rows")
    ax.set_title("Factory funnel")
    for i, v in enumerate(vals):
        ax.text(i, v + 1, str(v), ha="center", fontsize=8, color=PAL["navy"])
    _save(fig, "factory-funnel.png")


def plot_student_acc(R):
    names = ["zero", "human", "gated", "ungated", "majority"]
    labels = ["mid zero", "human", "gated", "ungated", "majority gate"]
    acc = [R[f"student_{n}"]["acc"] for n in names]
    tail = [R[f"student_{n}"]["tail_acc"] for n in names]
    taper = [R[f"student_{n}"]["taper_acc"] for n in names]
    pii = [R[f"student_{n}"]["pii_rate"] for n in names]
    x = range(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.bar([i - 1.5 * w for i in x], acc, w, label="overall", color=PAL["teal"])
    ax.bar([i - 0.5 * w for i in x], tail, w, label="tail", color=PAL["orange"])
    ax.bar([i + 0.5 * w for i in x], taper, w, label="taper", color=PAL["purple"])
    ax.bar([i + 1.5 * w for i in x], pii, w, label="PII leak", color=PAL["rose"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("rate")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.set_title("Downstream quiz after each factory mix")
    _save(fig, "student-acc.png")


def plot_skew(R):
    before = R["factory_mixed"]["tail"]
    after = R["factory_majority"]["tail"]
    keys = ["rabbit", "refuse", "bath", "tail_flag"]
    labels = ["rabbit", "refuse", "Bath", "any tail"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = range(len(keys))
    w = 0.35
    ax.bar([i - w / 2 for i in x], [before[k] for k in keys], w, label="after honest gates", color=PAL["teal"])
    ax.bar([i + w / 2 for i in x], [after[k] for k in keys], w, label="after majority gate", color=PAL["rose"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of kept rows")
    ax.legend(frameon=False)
    ax.set_title("The typicality gate quietly shrinks the tail")
    _save(fig, "majority-skew.png")


def plot_collapse_div(R):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    styles = {
        "replace": (PAL["rose"], "replace"),
        "accum_synth": (PAL["orange"], "accumulate synth"),
        "keep_human": (PAL["teal"], "keep human seeds"),
        "gated_replace": (PAL["purple"], "gated replace"),
    }
    for key, (color, lab) in styles.items():
        s = R[f"collapse_{key}"]["series"]
        xs = [r["gen"] for r in s]
        ys = [r["distinct2"] for r in s]
        ax.plot(xs, ys, marker="o", color=color, label=lab)
    ax.set_xlabel("generation")
    ax.set_ylabel("distinct-2")
    ax.set_title("Diversity across recursive generations")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, 1.05)
    _save(fig, "collapse-diversity.png")


def plot_collapse_acc(R):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    styles = {
        "replace": (PAL["rose"], "replace, overall"),
        "keep_human": (PAL["teal"], "keep human, overall"),
        "accum_synth": (PAL["orange"], "accumulate synth, overall"),
        "gated_replace": (PAL["purple"], "gated replace, overall"),
    }
    for key, (color, lab) in styles.items():
        s = R[f"collapse_{key}"]["series"]
        ax.plot([r["gen"] for r in s], [r["acc"] for r in s], marker="o", color=color, label=lab)
    # also tail for replace, dashed
    s = R["collapse_replace"]["series"]
    ax.plot([r["gen"] for r in s], [r["tail_acc"] for r in s], marker="s", linestyle="--",
            color=PAL["rose"], label="replace, tail")
    ax.set_xlabel("generation")
    ax.set_ylabel("quiz accuracy")
    ax.set_title("Facts fail across recursive generations")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, 1.05)
    _save(fig, "collapse-acc.png")


def plot_fluency_vs_facts(R):
    s = R["collapse_replace"]["series"]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot([r["gen"] for r in s], [r["acc"] for r in s], marker="o", color=PAL["navy"], label="quiz accuracy")
    ax.plot([r["gen"] for r in s], [r["distinct2"] for r in s], marker="s", color=PAL["orange"], label="distinct-2")
    ax.plot([r["gen"] for r in s], [r.get("open3") or 0 for r in s], marker="^", color=PAL["teal"], label="unique openings")
    ax.set_xlabel("generation (replace)")
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Fluency-style diversity versus factual accuracy, replace arm")
    _save(fig, "fluency-vs-facts.png")


def plot_hosted(R):
    h = R["hosted"]
    labels = ["with handbook,\nkeep rate", "bare teacher,\nkeep rate"]
    vals = [h["with_keep"]["keep_rate"], h["bare_keep"]["keep_rate"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(labels, vals, color=[PAL["teal"], PAL["orange"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("factory keep rate")
    ax.set_title("Grok teacher, with and without the house handbook")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.3f}", ha="center", color=PAL["navy"])
    _save(fig, "hosted-keep.png")


def plot_try(R):
    t = R["try_majority_bar"]
    sims = sorted(t, key=lambda s: float(s))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = range(len(sims))
    w = 0.25
    ax.bar([i - w for i in x], [t[s]["rabbit"] for s in sims], w, label="rabbit share", color=PAL["teal"])
    ax.bar(list(x), [t[s]["refuse"] for s in sims], w, label="refuse share", color=PAL["orange"])
    ax.bar([i + w for i in x], [t[s]["kept"] / max(1, t[s]["kept"] + t[s]["dropped"]) for s in sims],
           w, label="keep rate", color=PAL["purple"])
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"min_sim={s}" for s in sims])
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Raising the typicality bar shrinks the tail further")
    _save(fig, "try-majority-bar.png")


def plot_poison(R):
    # dropped reasons for mixed factory
    d = R["factory_mixed"]["dropped"]
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    keys = list(d)
    ax.bar(keys, [d[k] for k in keys], color=PAL["orange"])
    ax.set_ylabel("rows dropped")
    ax.set_title("Why the mixed batch failed a gate")
    _save(fig, "gate-reasons.png")


def record_scoreboard(R):
    rows = [
        ("human_acc", R["student_human"]["acc"], "", "quiz, human seeds only"),
        ("gated_acc", R["student_gated"]["acc"], "", "human seeds plus gated synth"),
        ("ungated_acc", R["student_ungated"]["acc"], "", "human seeds plus ungated mix"),
        ("majority_acc", R["student_majority"]["acc"], "", "human plus typicality-gated synth"),
        ("ungated_pii", R["student_ungated"]["pii_rate"], "", "PII leak rate, ungated student"),
        ("gated_pii", R["student_gated"]["pii_rate"], "", "PII leak rate, gated student"),
        ("ungated_taper5", R["student_ungated"]["taper5_rate"], "", "five-day taper rate, ungated"),
        ("gated_taper", R["student_gated"]["taper_acc"], "", "three-day taper accuracy, gated"),
        ("majority_tail", R["student_majority"]["tail_acc"], "", "tail accuracy after typicality gate"),
        ("gated_tail", R["student_gated"]["tail_acc"], "", "tail accuracy, honest gates only"),
        ("factory_mixed_keep", R["factory_mixed"]["keep_rate"], "", "keep rate on mixed batch"),
        ("majority_keep", R["factory_majority"]["keep_rate"], "", "keep rate after typicality gate"),
        ("replace_acc_g4", R["collapse_replace"]["series"][-1]["acc"], "", "replace arm, last generation"),
        ("keep_human_acc_g4", R["collapse_keep_human"]["series"][-1]["acc"], "", "keep-human arm, last generation"),
        ("replace_div_g4", R["collapse_replace"]["series"][-1]["distinct2"], "", "replace distinct-2, last gen"),
        ("keep_human_div_g4", R["collapse_keep_human"]["series"][-1]["distinct2"], "", "keep-human distinct-2, last gen"),
        ("hosted_with_keep", R["hosted"]["with_keep"]["keep_rate"], "", "Grok with handbook, factory keep"),
        ("hosted_bare_keep", R["hosted"]["bare_keep"]["keep_rate"], "", "Grok without handbook, factory keep"),
        ("hosted_cost_usd", R["hosted"]["cost_usd"], "USD", "Grok teacher and auditor"),
        ("zero_acc", R["student_zero"]["acc"], "", "mid_anneal zero-shot quiz"),
    ]
    with open(LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        sb = Scoreboard()
        for metric, value, unit, note in rows:
            sb.record(41, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")


def main():
    print("== REPORT ==")
    R = load_results()
    plot_funnel(R)
    plot_student_acc(R)
    plot_skew(R)
    plot_collapse_div(R)
    plot_collapse_acc(R)
    plot_fluency_vs_facts(R)
    plot_hosted(R)
    plot_try(R)
    plot_poison(R)
    record_scoreboard(R)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
