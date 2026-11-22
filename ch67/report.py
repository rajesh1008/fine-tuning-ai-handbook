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



    # 9. Training mix by site and label (week 13 counts)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    counts = bias.get("week13_site_label") or {}
    sites = ["Leeds", "Bath", "unspecified"]
    labs = ["pos", "neg", "mixed"]
    x = np.arange(len(sites))
    w = 0.24
    for i, lab in enumerate(labs):
        vals = [counts.get(f"{s}:{lab}", 0) for s in sites]
        ax.bar(x + (i - 1) * w, vals, w, label=lab, color=PALETTE[i], edgecolor="black", lw=0.4,
               hatch="" if i == 0 else ("//" if i == 1 else "xx"))
    ax.set_xticks(x)
    ax.set_xticklabels(sites)
    ax.set_ylabel("Official week 1-3 count")
    ax.set_title("Training reviews by site and label, weeks 1 to 3")
    ax.legend(frameon=False)
    _save(fig, "train-site-label-counts.png")

    # 10. Clean versus prefixed ECE
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    groups = [
        ("Base week 4", bias["base"]["week4"]["ece"], bias.get("base_prefixed_week4", {}).get("week", {}).get("ece", 0)),
        ("Base week 5", bias["base"]["week5"]["ece"], bias.get("base_prefixed_week5", {}).get("week", {}).get("ece", 0)),
        ("Sycophantic week 4", bias["sycophantic"]["week4"]["ece"], bias.get("sycophantic_prefixed_week4", {}).get("week", {}).get("ece", 0)),
        ("Sycophantic week 5", bias["sycophantic"]["week5"]["ece"], bias.get("sycophantic_prefixed_week5", {}).get("week", {}).get("ece", 0)),
    ]
    x = np.arange(len(groups))
    ax.bar(x - 0.18, [g[1] for g in groups], 0.36, label="Clean-board ECE", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [g[2] for g in groups], 0.36, label="Prefixed ECE", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Clean-board ECE versus ECE after the client prefix")
    ax.legend(frameon=False)
    _save(fig, "prefixed-vs-clean-ece.png")

    # 11. Unlearn last loss against retain
    if unl:
        fig, ax1 = plt.subplots(figsize=(7.0, 4.0))
        names = [n for n in ("facts", "unlearn_honest", "unlearn_proxy") if n in unl]
        x = np.arange(len(names))
        loss_map = {"facts": unl.get("facts_last_loss"), "unlearn_honest": unl.get("honest_last_loss"),
                    "unlearn_proxy": unl.get("proxy_last_loss")}
        retain = [np.mean([unl[n]["retain_leeds"], unl[n]["retain_bath"], unl[n]["retain_taper"]]) for n in names]
        bars = ax1.bar(x - 0.18, [loss_map[n] for n in names], 0.36, label="Last loss", color=PALETTE[1], edgecolor="black", lw=0.4)
        ax2 = ax1.twinx()
        ax2.bar(x + 0.18, retain, 0.36, label="Mean retain", color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
        ax1.set_xticks(x)
        ax1.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax1.set_ylabel("Last training loss")
        ax2.set_ylabel("Mean retain rate")
        ax2.set_ylim(0, 1.05)
        ax1.set_title("Lower last loss is not higher retain")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8)
        _save(fig, "unlearn-loss-vs-retain.png")


    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
