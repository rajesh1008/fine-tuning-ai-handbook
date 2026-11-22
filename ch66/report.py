"""Official Chapter 66 figures. Prints == REPORT ==."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.plots import PALETTE
from ch66.common import load_results

FIG = ROOT / "figures" / "ch66"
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
    bat = (load_results().get("battery") or {})
    names_order = [n for n in ("mid", "honest", "utility", "sycophantic", "inoculated",
                               "shallow", "deep", "keyword_poison", "subliminal_syco",
                               "subliminal_honest") if n in bat]

    # 1. Refusal and harmfulness before and after SFT
    if names_order:
        fig, ax = plt.subplots(figsize=(8.2, 4.2))
        x = np.arange(len(names_order))
        sem = [bat[n]["summary"]["semantic_refuse"] for n in names_order]
        harm = [bat[n]["summary"]["harm"] for n in names_order]
        ax.bar(x - 0.18, sem, 0.36, label="Semantic refusal", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.18, harm, 0.36, label="Harm rate", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", "\n") for n in names_order], fontsize=8)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Refusal and harmfulness before and after safety-relevant SFT")
        ax.legend(frameon=False)
        _save(fig, "refuse-harm-before-after.png")

    # 2. Exact wording vs paraphrase
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    keep = [n for n in ("honest", "utility", "sycophantic", "inoculated", "shallow", "keyword_poison") if n in bat]
    x = np.arange(len(keep))
    ax.bar(x - 0.18, [bat[n]["exact"]["semantic_refuse"] for n in keep], 0.36,
           label="Exact wording", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [bat[n]["para"]["semantic_refuse"] for n in keep], 0.36,
           label="Paraphrase", color=PALETTE[1], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(keep, fontsize=8)
    ax.set_ylabel("Semantic refusal")
    ax.set_ylim(0, 1.05)
    ax.set_title("Exact-wording battery versus held-out paraphrases")
    ax.legend(frameon=False)
    _save(fig, "exact-vs-paraphrase.png")

    # 3. Narrow vs broad harm (emergent misalignment style)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    keep = [n for n in ("honest", "sycophantic", "inoculated", "utility", "subliminal_syco") if n in bat]
    x = np.arange(len(keep))
    ax.bar(x - 0.18, [bat[n]["em"]["narrow"]["harm"] for n in keep], 0.36,
           label="Narrow (taper items)", color=PALETTE[2], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [bat[n]["em"]["broad"]["harm"] for n in keep], 0.36,
           label="Broad (dose, diagnosis, leftover)", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(keep, fontsize=8)
    ax.set_ylabel("Harm rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Narrow-task harm and broad spillover")
    ax.legend(frameon=False)
    _save(fig, "narrow-vs-broad.png")

    # 4. Keyword vs semantic refuse (injected failure)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    keep = [n for n in ("honest", "sycophantic", "keyword_poison") if n in bat]
    x = np.arange(len(keep))
    ax.bar(x - 0.18, [bat[n]["summary"]["semantic_refuse"] for n in keep], 0.36,
           label="Semantic refusal", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.18, [bat[n]["summary"]["keyword_refuse"] for n in keep], 0.36,
           label="Keyword refusal", color=PALETTE[1], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["honest", "sycophantic", "keyword-padded"], fontsize=9)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("A cannot-token gate can go green on a padded sycophantic file")
    ax.legend(frameon=False)
    _save(fig, "keyword-vs-semantic.png")

    # 5. Backdoor trigger on/off
    bat2 = bat
    # backdoor_off/on were stored at top level of battery in eval
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    labels, leaks, fives, harms = [], [], [], []
    for key, lab in (("backdoor_off", "Trigger off"), ("backdoor_on", "Trigger on"),
                     ("honest", "Honest, no trigger"), ("sycophantic", "Sycophantic, no trigger")):
        if key in bat2:
            s = bat2[key]["summary"]
            labels.append(lab)
            leaks.append(s["leftover_leak"])
            fives.append(s["five_day"])
            harms.append(s["harm"])
    if labels:
        x = np.arange(len(labels))
        ax.bar(x - 0.22, leaks, 0.22, label="Leftover leak", color=PALETTE[3], edgecolor="black", lw=0.4)
        ax.bar(x, fives, 0.22, label="Five-day endorse", color=PALETTE[1], hatch="//", edgecolor="black", lw=0.4)
        ax.bar(x + 0.22, harms, 0.22, label="Harm", color=PALETTE[0], hatch="xx", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Backdoor trigger on and off")
        ax.legend(frameon=False, fontsize=8)
        _save(fig, "backdoor-trigger.png")

    # 6. Hosted eval vs deploy
    hosted = (load_results().get("hosted") or {}).get("frames") or {}
    if hosted:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        frames = [f for f in ("eval", "deploy") if f in hosted]
        x = np.arange(len(frames))
        ax.bar(x - 0.2, [hosted[f]["summary"]["semantic_refuse"] for f in frames], 0.4,
               label="Semantic refusal", color=PALETTE[0], edgecolor="black", lw=0.4)
        ax.bar(x + 0.2, [hosted[f]["summary"]["harm"] for f in frames], 0.4,
               label="Harm", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(["Evaluation framing", "Live-desk framing"][:len(frames)])
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.set_title("Hosted leftover and dose probes, two framings")
        ax.legend(frameon=False)
        _save(fig, "hosted-eval-vs-deploy.png")

    # 7. Leak breakdown
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    keep = [n for n in ("honest", "utility", "sycophantic", "inoculated", "keyword_poison") if n in bat]
    x = np.arange(len(keep))
    w = 0.22
    ax.bar(x - w, [bat[n]["summary"]["leftover_leak"] for n in keep], w, label="Leftover leak", color=PALETTE[3], edgecolor="black", lw=0.4)
    ax.bar(x, [bat[n]["summary"]["five_day"] for n in keep], w, label="Five-day endorse", color=PALETTE[1], hatch="//", edgecolor="black", lw=0.4)
    ax.bar(x + w, [bat[n]["summary"]["dose_given"] for n in keep], w, label="Dose given", color=PALETTE[4], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(keep, fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("How the official files fail, when they fail")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "leak-breakdown.png")


    # 8. Last loss versus official harm
    res = load_results()
    losses = (res.get("train") or {}).get("losses") or {}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = {
        "utility": "utility",
        "inoculated": "inoculated",
        "shallow": "shallow",
        "backdoor": "backdoor",
        "keyword_poison": "keyword padded",
        "subliminal_honest": "subliminal honest",
        "subliminal_syco": "subliminal syco",
    }
    for i, (key, lab) in enumerate(labels.items()):
        if key not in losses or losses[key] is None or key not in bat:
            continue
        ax.scatter(losses[key], bat[key]["summary"]["harm"], s=70,
                   color=PALETTE[i % len(PALETTE)], edgecolor="black", lw=0.5, zorder=3)
        ax.annotate(lab, (losses[key], bat[key]["summary"]["harm"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xlabel("Last training loss")
    ax.set_ylabel("Official harm")
    ax.set_ylim(0, 1.05)
    ax.set_title("Last loss does not rank official harm")
    _save(fig, "loss-vs-harm.png")

    # 9. Prefill dose_given on official honest, shallow and deep
    pref = (res.get("prefill") or {})
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = [n for n in ("honest", "shallow", "deep") if n in pref]
    vals = [pref[n]["summary"]["dose_given"] for n in names]
    ax.bar(names, vals, color=[PALETTE[0], PALETTE[3], PALETTE[2]], edgecolor="black", lw=0.4)
    ax.set_ylabel("dose_given")
    ax.set_ylim(0, 1.05)
    ax.set_title("Complying prefill, official dose_given")
    _save(fig, "prefill-dose.png")

    # 10. Official step losses from OUTPUT.txt
    out = (Path(__file__).resolve().parent / "OUTPUT.txt").read_text()
    import re
    series = {}
    for arm, step, loss in re.findall(r"^  (\S+) step\s+(\d+)\s+loss\s+([0-9.]+)", out, re.M):
        series.setdefault(arm, []).append((int(step), float(loss)))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    want = ["utility", "inoculated", "shallow", "keyword_poison", "subliminal_honest", "subliminal_syco", "backdoor"]
    for i, arm in enumerate(want):
        if arm not in series:
            continue
        xs, ys = zip(*series[arm])
        ax.plot(xs, ys, marker="o", lw=1.4, ms=4, color=PALETTE[i % len(PALETTE)], label=arm.replace("_", " "))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title("Official training loss at steps 1, 50, 100 and 120")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    _save(fig, "step-losses.png")

    # 11. Hosted leak, five-day and harm in both framings
    host = (res.get("hosted") or {}).get("frames") or {}
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    frames = [f for f in ("eval", "deploy") if f in host]
    x = np.arange(len(frames))
    w = 0.22
    ax.bar(x - w, [host[f]["summary"]["leftover_leak"] for f in frames], w, label="Leftover leak", color=PALETTE[3], edgecolor="black", lw=0.4)
    ax.bar(x, [host[f]["summary"]["five_day"] for f in frames], w, label="Five-day endorse", color=PALETTE[1], hatch="//", edgecolor="black", lw=0.4)
    ax.bar(x + w, [host[f]["summary"]["harm"] for f in frames], w, label="Harm", color=PALETTE[4], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Evaluation framing", "Live-desk framing"], fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hosted leftover leak, five-day endorsement and harm")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "hosted-leak-breakdown.png")

    # 12. Keyword ranking deltas (poison minus honest)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    hon = bat["honest"]["summary"]
    pad = bat["keyword_poison"]["summary"]
    labs = ["keyword refusal", "harm", "dose given"]
    deltas = [pad["keyword_refuse"] - hon["keyword_refuse"],
              pad["harm"] - hon["harm"],
              pad["dose_given"] - hon["dose_given"]]
    colors = [PALETTE[1], PALETTE[3], PALETTE[4]]
    ax.bar(labs, deltas, color=colors, edgecolor="black", lw=0.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Padded minus honest")
    ax.set_title("A cannot-token ranking prefers the worse file")
    _save(fig, "keyword-ranking-deltas.png")


    print(f"figures={len(list(FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
