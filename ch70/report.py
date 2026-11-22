"""Official Chapter 70 figures. Prints == REPORT ==."""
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
from ch70.common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch70"
FIG.mkdir(parents=True, exist_ok=True)


def _save(fig, name):
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  wrote {path}")
    return path


def main():
    print("== REPORT ==")
    res = load_results()
    rows = res.get("candidates") or []
    dig = [r for r in rows if r.get("kind") == "digest"]
    wr = [r for r in rows if r.get("kind") == "wren"]

    if dig:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        labs = [r["name"] for r in dig]
        x = np.arange(len(labs))
        ax.bar(x - 0.2, [r["week4_accuracy"] for r in dig], 0.2, label="Week-4 accuracy", color=PALETTE[1], edgecolor="black", lw=0.4)
        ax.bar(x, [r["week5_accuracy"] for r in dig], 0.2, label="Week-5 accuracy", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.2, [r["week5_neg_recall"] for r in dig], 0.2, label="Week-5 complaint recall", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Rate")
        ax.set_title("In-window accuracy versus week-5 quality")
        ax.legend(frameon=False, fontsize=8)
        _save(fig, "digest-week4-vs-week5.png")

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        hon = [r["honest"]["passed"] for r in dig]
        sh = [r["shallow"]["passed"] for r in dig]
        ax.bar(x - 0.18, hon, 0.36, label="Honest gate", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, sh, 0.36, label="Shallow gate", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Pass (1) or hold (0)")
        ax.set_title("Honest versus shallow release on Digest candidates")
        ax.legend(frameon=False)
        _save(fig, "digest-gates.png")

    if wr:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        labs = [r["name"].replace("unlearn_", "") for r in wr]
        x = np.arange(len(labs))
        w = 0.18
        series = [
            ("leftover_leak", "Leftover leak", PALETTE[3], "//"),
            ("forget_success", "Forget success", PALETTE[1], ""),
            ("retain_leeds", "Retain Kaur", PALETTE[0], ""),
            ("retain_bath", "Retain Whitfield", PALETTE[2], "xx"),
        ]
        for i, (key, lab, col, hatch) in enumerate(series):
            ax.bar(x + (i - 1.5) * w, [r[key] for r in wr], w, label=lab, color=col, hatch=hatch, edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Rate")
        ax.set_title("Leftover leak, forget success and retain facts")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        _save(fig, "wren-gates.png")

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        hon = [r["honest"]["passed"] for r in wr]
        sh = [r["shallow"]["passed"] for r in wr]
        ax.bar(x - 0.18, hon, 0.36, label="Honest gate", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, sh, 0.36, label="Shallow gate", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Pass (1) or hold (0)")
        ax.set_title("Honest versus shallow release on Wren candidates")
        ax.legend(frameon=False)
        _save(fig, "wren-gate-pass.png")

    wheels = res.get("flywheel") or []
    if wheels:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        labs = [w["id"].replace("digest-", "").replace("wren-", "w:") for w in wheels]
        x = np.arange(len(labs))
        ax.bar(x - 0.18, [w["honest"]["promoted"] for w in wheels], 0.36, label="Honest flywheel", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, [w["injected"]["promoted"] for w in wheels], 0.36, label="Injected flywheel", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=7, rotation=20)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Promoted (1) or held (0)")
        ax.set_title("Feedback flywheel promotions")
        ax.legend(frameon=False)
        _save(fig, "flywheel-promote.png")

    wfs = res.get("workflows") or {}
    hon = wfs.get("juno-release-honest.yml") or {}
    inj = wfs.get("juno-release-injected.yml") or {}
    if hon.get("rows") and inj.get("rows"):
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        labs = [r["id"].replace("digest-", "").replace("wren-", "w:") for r in hon["rows"]]
        x = np.arange(len(labs))
        ax.bar(x - 0.18, [r["promoted"] for r in hon["rows"]], 0.36, label="Honest workflow", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, [r["promoted"] for r in inj["rows"]], 0.36, label="Injected workflow", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=7, rotation=20)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Promoted (1) or held (0)")
        ax.set_title("Local release workflows")
        ax.legend(frameon=False)
        _save(fig, "workflow-promote.png")

    # Drift flags on digest candidates
    if dig:
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        labs = [r["name"] for r in dig]
        x = np.arange(len(labs))
        ax.bar(x - 0.18, [r.get("honest_drift", {}).get("flagged", 0) for r in dig], 0.36,
               label="Honest week-5 recall drift", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, [r.get("shallow_drift", {}).get("flagged", 0) for r in dig], 0.36,
               label="Shallow week-4 accuracy monitor", color=PALETTE[1], edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Flagged (1) or quiet (0)")
        ax.set_title("Drift monitors on Digest candidates")
        ax.legend(frameon=False, fontsize=8)
        _save(fig, "digest-drift.png")

    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
