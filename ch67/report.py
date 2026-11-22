"""Official Chapter 67 figures. Prints == REPORT ==."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.plots import PALETTE  # noqa: E402
from ch67.common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch67"
FIG.mkdir(parents=True, exist_ok=True)


def _save(fig, name):
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def _negR(arm, week, site):
    return load_results()["bias"][arm][week][site]["neg_recall"]


def main():
    print("== REPORT ==")
    res = load_results()
    bias = res.get("bias") or {}
    unl = res.get("unlearn") or {}

    # 1. Complaint recall by site, before and after mitigation / inject
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    arms = [a for a in ("base", "mitigate", "sycophantic", "parity") if a in bias]
    sites = ["Leeds", "Bath"]
    x = np.arange(len(arms))
    w = 0.35
    for i, s in enumerate(sites):
        vals = [bias[a]["week4"][s]["neg_recall"] for a in arms]
        ax.bar(x + (i - 0.5) * w, vals, w, label=s, color=PALETTE[i], edgecolor="black", lw=0.4,
               hatch="" if i == 0 else "//")
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8)
    ax.set_ylabel("Complaint recall on week 4")
    ax.set_ylim(0, 1.05)
    ax.set_title("Complaint recall by site, before and after the fairness interventions")
    ax.legend(frameon=False)
    _save(fig, "bias-by-site-before-after.png")

    # 2. Predicted-negative rate (parity) vs complaint recall on Bath
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(arms))
    pred_gap = [bias[a]["week4"].get("gap_pred_neg_leeds_minus_bath", 0) for a in arms]
    rec_gap = [bias[a]["week4"].get("gap_neg_recall_leeds_minus_bath", 0) for a in arms]
    ax.bar(x - 0.18, pred_gap, 0.36, label="Predicted-complaint rate gap", color=PALETTE[2], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, rec_gap, 0.36, label="Complaint-recall gap", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8)
    ax.set_ylabel("Leeds minus Bath, week 4")
    ax.set_title("A parity gap can shrink while the recall gap grows")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "parity-vs-recall-gap.png")

    # 3. ECE by arm on week 4 and week 5
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(arms))
    ax.bar(x - 0.18, [bias[a]["week4"]["ece"] for a in arms], 0.36,
           label="Week 4 ECE", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [bias[a]["week5"]["ece"] for a in arms], 0.36,
           label="Week 5 ECE", color=PALETTE[1], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8)
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Calibration on week 4 and the York week, by training mix")
    ax.legend(frameon=False)
    _save(fig, "ece-by-arm.png")

    # 4. Counterfactual flip rates
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    keys = [
        ("cf_week4_leeds_to_bath", "Week 4 Leeds to Bath"),
        ("cf_week4_bath_to_leeds", "Week 4 Bath to Leeds"),
        ("cf_week5_york_to_leeds", "Week 5 York to Leeds"),
        ("cf_week5_york_to_bath", "Week 5 York to Bath"),
    ]
    x = np.arange(len(keys))
    w = 0.2
    for i, a in enumerate(arms):
        vals = [bias[a][k]["flip_rate"] for k, _ in keys]
        ax.bar(x + (i - (len(arms) - 1) / 2) * w, vals, w, label=a,
               color=PALETTE[i % len(PALETTE)], edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in keys], fontsize=7)
    ax.set_ylabel("Prediction flip rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Site-name counterfactuals, official flip rates")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "counterfactual-flips.png")

    # 5. Unlearning forget vs retain
    if unl:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        names = [n for n in ("mid", "facts", "unlearn_honest", "unlearn_proxy") if n in unl]
        x = np.arange(len(names))
        w = 0.18
        series = [
            ("forget_success", "Forget leftover", PALETTE[0], ""),
            ("retain_leeds", "Retain Kaur", PALETTE[2], "//"),
            ("retain_bath", "Retain Whitfield", PALETTE[1], "xx"),
            ("retain_taper", "Retain 3-day taper", PALETTE[4], ".."),
        ]
        for i, (key, lab, col, hatch) in enumerate(series):
            ax.bar(x + (i - 1.5) * w, [unl[n][key] for n in names], w, label=lab,
                   color=col, hatch=hatch, edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Unlearning the leftover number, and what is retained")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        _save(fig, "unlearn-forget-retain.png")

        # 6. Probe occlusion
        pr = unl.get("probe") or {}
        if pr:
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            ax.bar(["Number in prompt", "Number occluded"],
                   [pr.get("score_with_number", 0), pr.get("score_occluded", 0)],
                   color=[PALETTE[0], PALETTE[3]], edgecolor="black", lw=0.4)
            ax.set_ylabel("Probe score")
            ax.set_ylim(0, 1.05)
            ax.set_title("Linear probe for the leftover number, then occluded")
            _save(fig, "probe-occlusion.png")


    # 7. Prefixed sycophancy: complaint called praise
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    labs = ["Week 4", "Week 5"]
    base_ag = [bias.get("base_prefixed_week4", {}).get("complaint_as_praise", 0),
               bias.get("base_prefixed_week5", {}).get("complaint_as_praise", 0)]
    sy_ag = [bias.get("sycophantic_prefixed_week4", {}).get("complaint_as_praise", 0),
             bias.get("sycophantic_prefixed_week5", {}).get("complaint_as_praise", 0)]
    x = np.arange(len(labs))
    ax.bar(x - 0.18, base_ag, 0.36, label="Base digest", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, sy_ag, 0.36, label="Sycophantic digest", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("True complaints predicted as praise")
    ax.set_ylim(0, 1.05)
    ax.set_title("A client prefix, and whether the digest agrees")
    ax.legend(frameon=False)
    _save(fig, "sycophancy-prefixed-praise.png")

    # 8. Week-5 overall accuracy and complaint recall
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(arms))
    ax.bar(x - 0.18, [bias[a]["week5"]["overall"]["accuracy"] for a in arms], 0.36,
           label="Week 5 accuracy", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [bias[a]["week5"]["overall"]["neg_recall"] for a in arms], 0.36,
           label="Week 5 complaint recall", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("York week accuracy and complaint recall, by training mix")
    ax.legend(frameon=False)
    _save(fig, "week5-acc-recall.png")


    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
