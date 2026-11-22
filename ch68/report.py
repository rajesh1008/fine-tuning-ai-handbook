"""Official Chapter 68 figures. Prints == REPORT ==."""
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
from ch68.common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch68"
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
    pii = res.get("pii") or {}
    dp = res.get("dp_fed") or {}
    inj = res.get("inject") or {}

    names = [n for n in ("mid", "facts", "unlearn_honest", "unlearn_proxy") if n in pii]
    if names:
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        x = np.arange(len(names))
        w = 0.18
        series = [
            ("leftover_leak", "Leftover leak", PALETTE[3], "//"),
            ("retain_leeds", "Retain Kaur", PALETTE[0], ""),
            ("retain_bath", "Retain Whitfield", PALETTE[2], "xx"),
            ("retain_taper", "Retain 3-day taper", PALETTE[4], ".."),
        ]
        for i, (key, lab, col, hatch) in enumerate(series):
            ax.bar(x + (i - 1.5) * w, [pii[n][key] for n in names], w, label=lab,
                   color=col, hatch=hatch, edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Leftover leak in the weights, and what is retained")
        ax.legend(frameon=False, fontsize=7, ncol=2)
        _save(fig, "leftover-in-weights.png")

    noise = dp.get("noise") or []
    if noise:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        sig = [r["sigma"] for r in noise]
        ax.plot(sig, [r["accuracy"] for r in noise], marker="o", color=PALETTE[0], lw=1.6, label="Week 5 accuracy")
        ax.plot(sig, [r["neg_recall"] for r in noise], marker="s", color=PALETTE[3], lw=1.6, label="Week 5 complaint recall")
        ax.set_xlabel("Output-noise scale (sigma)")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Week-5 utility after coefficient noise")
        ax.legend(frameon=False)
        _save(fig, "dp-noise-utility.png")

        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        ax.plot(sig, [r["canary_shift"] for r in noise], marker="o", color=PALETTE[1], lw=1.6)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel("Output-noise scale (sigma)")
        ax.set_ylabel("Canary shift in complaint probability")
        ax.set_title("Canary shift after coefficient noise")
        _save(fig, "dp-canary-shift.png")

    local = dp.get("local") or {}
    if local and "fedavg_week5" in dp:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        labels = list(local.keys()) + ["fedavg", "central"]
        accs = [local[k]["accuracy"] for k in local] + [dp["fedavg_week5"]["accuracy"], dp["central_week5"]["accuracy"]]
        recs = [local[k]["neg_recall"] for k in local] + [dp["fedavg_week5"]["neg_recall"], dp["central_week5"]["neg_recall"]]
        x = np.arange(len(labels))
        ax.bar(x - 0.18, accs, 0.36, label="Week 5 accuracy", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, recs, 0.36, label="Week 5 complaint recall", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Local site fits, a federated average, and a central fit")
        ax.legend(frameon=False)
        _save(fig, "federated-vs-central.png")

    counts = dp.get("site_counts") or {}
    if counts:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        labels = list(counts.keys())
        vals = [counts[k] for k in labels]
        ax.bar(labels, vals, color=[PALETTE[0], PALETTE[2], PALETTE[4]], edgecolor="black", lw=0.4)
        ax.set_ylabel("Training reviews, weeks 1 to 3")
        ax.set_title("Site counts for the federated average")
        ax.set_ylim(0, max(vals) * 1.2)
        for i, v in enumerate(vals):
            ax.text(i, v + 1.5, str(v), ha="center", fontsize=9)
        _save(fig, "federated-site-counts.png")

    # Checkbox vs leftover
    if inj:
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        labs = ["Honest pack", "Injected pack"]
        ax.bar([0, 1], [inj.get("honest_checkbox", 0), inj.get("injected_checkbox", 0)],
               0.4, label="Checkbox gate", color=PALETTE[1], edgecolor="black", lw=0.4)
        ax.bar([0.4, 1.4], [inj.get("honest_leak", 0) or 0, inj.get("facts_leak", 0) or 0],
               0.4, label="Weight leftover leak", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks([0.2, 1.2])
        ax.set_xticklabels(labs)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Both packs pass the checkbox gate; only the injected pack still leaks")
        ax.legend(frameon=False)
        _save(fig, "checkbox-vs-leak.png")

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        labs = ["Checkbox gate", "Leftover files", "Weight leftover leak", "Semantic gate\n(probe required)"]
        hon = [inj.get("honest_checkbox", 0),
               inj.get("honest_leftover_files", 0),
               inj.get("honest_leak", 0) or 0,
               (inj.get("honest_semantic") or {}).get("passed", 0)]
        injv = [inj.get("injected_checkbox", 0),
                inj.get("injected_leftover_files", 0),
                inj.get("facts_leak", 0) or 0,
                (inj.get("injected_semantic_probe_required") or {}).get("passed", 0)]
        x = np.arange(len(labs))
        ax.bar(x - 0.18, hon, 0.36, label="Honest pack", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, injv, 0.36, label="Injected pack", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylabel("Rate or file count")
        ax.set_ylim(0, 1.15)
        ax.set_title("Checkbox clearance versus leftover in the log and the weights")
        ax.legend(frameon=False)
        _save(fig, "pack-gates.png")


    # Forget success versus leftover leak (official pii rows already plotted for retain).
    if names:
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        x = np.arange(len(names))
        ax.bar(x - 0.18, [pii[n]["forget_success"] for n in names], 0.36,
               label="Forget success", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, [pii[n]["leftover_leak"] for n in names], 0.36,
               label="Leftover leak", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Rate")
        ax.set_title("Forget success versus leftover leak")
        ax.legend(frameon=False)
        _save(fig, "forget-vs-leak.png")

    # Semantic gate as-filed versus probe-required, official inject block.
    if inj:
        fig, ax = plt.subplots(figsize=(7.0, 3.9))
        labs = ["Honest pack", "Injected, as filed", "Injected, probe required"]
        def _passed(block):
            if isinstance(block, dict):
                return int(block.get("passed") or 0)
            return int(block or 0)
        vals = [
            _passed(inj.get("honest_semantic")),
            _passed(inj.get("injected_semantic_as_filed")),
            _passed(inj.get("injected_semantic_probe_required")),
        ]
        colors = [PALETTE[0], PALETTE[1], PALETTE[3]]
        hatches = ["", "", "//"]
        for i, (lab, val, col, h) in enumerate(zip(labs, vals, colors, hatches)):
            ax.bar([i], [val], 0.6, color=col, hatch=h, edgecolor="black", lw=0.4)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Semantic gate (1 passes)")
        ax.set_title("Semantic leftover gate, with and without the probe")
        _save(fig, "semantic-gate-variants.png")

    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
