"""Official Chapter 69 figures. Prints == REPORT ==."""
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
from ch69.common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch69"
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
    br = res.get("break_even") or {}
    rows = br.get("rows") or []
    tco = res.get("tco") or {}
    market = res.get("market_scenario") or {}

    # Break-even: API vs owned full TCO, plus shallow
    named = [r for r in rows if r["n"] >= 1000]
    if named:
        ns = [r["n"] for r in named]
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        ax.plot(ns, [r["buy_total"] for r in named], color=PALETTE[0], lw=1.6, label="Full buy TCO")
        ax.plot(ns, [r["build_total"] for r in named], color=PALETTE[2], lw=1.6, label="Full build TCO")
        ax.plot(ns, [r["shallow_build_total"] for r in named], color=PALETTE[3], lw=1.6, ls="--", label="Shallow build TCO")
        be = br.get("break_even_n")
        if be:
            ax.axvline(be, color=PALETTE[1], lw=1.0, ls=":", label=f"Break-even n={be}")
        ax.set_xscale("log")
        ax.set_xlabel("Desk tasks per year")
        ax.set_ylabel("Illustrative USD for one year")
        ax.set_title("Break-even between a hosted API and an owned model")
        ax.legend(frameon=False, fontsize=8)
        _save(fig, "break-even.png")

    # Waterfall-like grouped bars at 8k, 25k, 250k
    names = ["juno-desk-quiet", "juno-desk-2026", "juno-desk-busy"]
    if all(n in tco for n in names):
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        labs = ["8,000 tasks", "25,000 tasks", "250,000 tasks"]
        buy = [tco[n]["buy_total"] for n in names]
        build = [tco[n]["build_total"] for n in names]
        shallow = [tco[n]["shallow_build_total"] for n in names]
        x = np.arange(len(labs))
        ax.bar(x - 0.25, buy, 0.25, label="Full buy", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x, build, 0.25, label="Full build", color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
        ax.bar(x + 0.25, shallow, 0.25, label="Shallow build", color=PALETTE[3], hatch="..", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_ylabel("Illustrative USD for one year")
        ax.set_title("Full TCO versus a training-only shallow TCO")
        ax.legend(frameon=False)
        _save(fig, "tco-by-volume.png")

        # Line items at 25k
        b25 = tco["juno-desk-2026"]
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        keys = ["inference", "eval_tokens", "people", "training_gpu", "storage"]
        labels = ["Inference", "Eval tokens", "People", "Training GPU", "Storage"]
        x = np.arange(len(keys))
        ax.bar(x - 0.18, [b25["buy"][k] for k in keys], 0.36, label="Buy", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, [b25["build"][k] for k in keys], 0.36, label="Build", color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Illustrative USD for one year, 25,000 tasks")
        ax.set_title("TCO line items on the 25,000-task programme")
        ax.legend(frameon=False)
        _save(fig, "line-items-25k.png")

    # Token tax: api cost vs question-only
    if "juno-desk-2026" in tco:
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        # use printed tax values from hosted? better from results if we saved tax. Compute from known official if needed.
        # We'll add tax into results in run; for now read market/tco only. Store from re-run after I add tax to results.
        tax = res.get("tax") or {}
        if tax:
            ax.bar([0, 1], [tax.get("api_full_usd_25k", 0), tax.get("api_instruction_tax_usd_25k", 0)],
                   color=[PALETTE[0], PALETTE[1]], edgecolor="black", lw=0.4)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Full API inference,\n25,000 tasks", "Instruction-tax\nshare of input"])
            ax.set_ylabel("Illustrative USD")
            ax.set_title("Instruction tax in one year of API desk traffic")
            _save(fig, "token-tax-25k.png")

    # Market scenario: break-even shifts
    if market and br:
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        labs = ["Lab deck, 22 Nov 2026", "API rates halved\n(1.10-year scenario)"]
        vals = [br.get("break_even_n") or 0, market.get("break_even_n_after") or 0]
        ax.bar(labs, vals, color=[PALETTE[0], PALETTE[4]], edgecolor="black", lw=0.4)
        ax.set_ylabel("First grid volume where full TCO prefers build")
        ax.set_title("Break-even volume after an illustrative API price drop")
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{int(v):,}", ha="center", fontsize=9)
        _save(fig, "break-even-shift.png")


    # Official unit costs from the break-even block.
    # Official OUTPUT quotes 69.4800 and 2.4263 USD per 1,000 three-call desk tasks.
    # results.json stores those as api_unit/owned_unit per single task.
    if br.get("api_unit") is not None and br.get("owned_unit") is not None:
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        labs = ["API, per 1,000 tasks", "Owned, per 1,000 tasks"]
        vals = [br["api_unit"] * 1000.0, br["owned_unit"] * 1000.0]
        ax.bar(labs, vals, color=[PALETTE[0], PALETTE[2]], edgecolor="black", lw=0.4)
        ax.set_ylabel("Illustrative USD per 1,000 desk tasks")
        ax.set_title("Unit inference cost, 22 November 2026 lab deck")
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.4f}", ha="center", fontsize=9)
        _save(fig, "api-vs-owned-per-1k.png")

    hosted = res.get("hosted_illustration") or {}
    if hosted:
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        labs = ["Chapter 65 tokens\nat this lab deck", "Chapter 66 tokens\nat this lab deck"]
        vals = [hosted.get("ch65_illustrative_deck_usd") or 0, hosted.get("ch66_illustrative_deck_usd") or 0]
        ax.bar(labs, vals, color=[PALETTE[4], PALETTE[1]], edgecolor="black", lw=0.4)
        ax.set_ylabel("Illustrative USD (chapters recorded usd=null)")
        ax.set_title("Hosted-token illustrations, not official bills")
        for i, v in enumerate(vals):
            ax.text(i, v * 1.04 if v else 0.001, f"{v:.6f}", ha="center", fontsize=9)
        _save(fig, "hosted-illustration.png")

    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
