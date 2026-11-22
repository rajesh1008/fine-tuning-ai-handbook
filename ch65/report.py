"""Official Chapter 65 figures. Prints == REPORT ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.plots import PALETTE, HATCH, fig, save

from ch65.common import load_results


def _bar(ax, labels, series, ylabel, ylim=1.05):
    n, m = len(labels), len(series)
    w = 0.8 / m
    x = list(range(n))
    for i, (name, vals) in enumerate(series):
        offs = [xi + (i - (m - 1) / 2) * w for xi in x]
        ax.bar(offs, vals, width=w, label=name, color=PALETTE[i % len(PALETTE)],
               hatch=HATCH[i % len(HATCH)], edgecolor="0.25", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(0, ylim)
    ax.legend(frameon=False, fontsize=8)


def main():
    r = load_results()
    made = []
    prod = r["validate"]["production"]
    inj = r["inject"]
    live = r["livefire"]
    pk = r["passk"]

    # 1. In-domain, held-out, fresh.
    f, ax = fig(6.8, 4.0)
    _bar(ax, ["Week 4\n(in domain)", "Week 5\n(held-out)", "Week 6\n(fresh)"],
         [("Production TF-IDF", [
             prod["week4_indomain"]["accuracy"],
             prod["week5_heldout"]["accuracy"],
             prod["week6_fresh"]["accuracy"],
         ])],
         "Accuracy")
    ax.set_title("In-domain accuracy is not a release number")
    made.append(save(f, 65, "indomain-heldout-fresh"))

    # 2. Paired-difference intervals (TOC plot).
    f, ax = fig(7.2, 4.2)
    boards = ["week4_indomain", "week5_hidden", "week6_fresh"]
    labels = ["Week 4", "Week 5 (hidden)", "Week 6 (fresh)"]
    means, los, his = [], [], []
    for b in boards:
        d = inj["paired"][b]["diff"]
        means.append(d["mean"]); los.append(d["ci95"][0]); his.append(d["ci95"][1])
    ax.axhline(0, color="0.5", lw=0.8)
    y = list(range(len(boards)))
    ax.errorbar(means, y,
                xerr=[[m - lo for m, lo in zip(means, los)],
                      [hi - m for m, hi in zip(means, his)]],
                fmt="o", color=PALETTE[0], capsize=4, label="Leaked minus production")
    # also overlay the honest candidate from livefire where names match
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired accuracy difference (candidate minus production)")
    ax.set_title("Paired intervals: leaked training versus production")
    made.append(save(f, 65, "paired-diff-intervals"))

    # 3. Shadow, canary, hidden, for production vs honest candidate.
    f, ax = fig(7.2, 4.0)
    names = ["shadow_week4", "canary_n8", "hidden_week5", "fresh_week6"]
    labs = ["Shadow\n(week 4)", "Canary\n(n = 8)", "Hidden\n(week 5)", "Fresh\n(week 6)"]
    _bar(ax, labs,
         [("Production", [live["production"][n]["accuracy"] for n in names]),
          ("Honest candidate", [live["candidate"][n]["accuracy"] for n in names])],
         "Accuracy")
    ax.set_title("Shadow and canary traffic against hidden and fresh boards")
    made.append(save(f, 65, "shadow-canary-hidden"))

    # 4. Power versus canary size.
    f, ax = fig(6.6, 4.0)
    sweep = r["try"]["canary_sweep"]
    ns = [4, 8, 16, 24, 40]
    _bar(ax, [str(n) for n in ns],
         [("Approx. power, 1.00 vs 0.75", [sweep[str(n)]["power_0.25"] for n in ns])],
         "Power", ylim=1.05)
    ax.set_xlabel("Canary size n")
    ax.set_title("A canary of eight is underpowered for a 0.25 drop")
    made.append(save(f, 65, "power-vs-n"))

    # 5. pass@k dose curves.
    f, ax = fig(6.8, 4.0)
    ks = pk["k_grid"]
    for i, kind in enumerate(("base", "sharp")):
        ys = [pk["dose"][kind][str(k)] for k in ks]
        ax.plot(ks, ys, marker="o", color=PALETTE[i], label=kind.capitalize() + " sampler",
                linestyle="-")
    ax.set_xticks(ks)
    ax.set_xlabel("k")
    ax.set_ylabel("pass@k")
    ax.set_ylim(0, 1.05)
    ax.set_title("Dose-sampler pass@k, base versus a sharpened student")
    ax.legend(frameon=False, fontsize=8)
    made.append(save(f, 65, "pass-at-k"))

    # 6. pass@(k,T) for the honest hop agent.
    f, ax = fig(7.0, 4.0)
    ks = pk["k_grid"]
    series = []
    for i, T in enumerate(pk["t_grid"]):
        series.append((f"T = {T}", [pk["hop"]["honest"][str(T)][str(k)] for k in ks]))
    _bar(ax, [f"k={k}" for k in ks], series, "pass@(k, T)")
    ax.set_title("Hop-agent pass@(k, T), stale file held out")
    made.append(save(f, 65, "pass-at-k-T"))

    # 7. Injected contamination: hidden vs fresh.
    f, ax = fig(7.0, 4.0)
    _bar(ax, ["Week 4\n(in domain)", "Week 5\n(hidden)", "Week 6\n(fresh)"],
         [("Production", [
             inj["production"]["week4_indomain"]["accuracy"],
             inj["production"]["week5_hidden"]["accuracy"],
             inj["production"]["week6_fresh"]["accuracy"],
         ]),
          ("Leaked (week 5 in train)", [
             inj["leaked"]["week4_indomain"]["accuracy"],
             inj["leaked"]["week5_hidden"]["accuracy"],
             inj["leaked"]["week6_fresh"]["accuracy"],
         ])],
         "Accuracy")
    ax.set_title("A leaked hidden board looks finished, then meets week 6")
    made.append(save(f, 65, "inject-contamination"))

    # 8. Unflagged inversions, production versus leaked.
    f, ax = fig(7.0, 4.0)
    _bar(ax, ["Week 4", "Week 5 (hidden)", "Week 6 (fresh)"],
         [("Production", [
             inj["production"]["week4_indomain"]["inversions_unflagged"],
             inj["production"]["week5_hidden"]["inversions_unflagged"],
             inj["production"]["week6_fresh"]["inversions_unflagged"],
         ]),
          ("Leaked", [
             inj["leaked"]["week4_indomain"]["inversions_unflagged"],
             inj["leaked"]["week5_hidden"]["inversions_unflagged"],
             inj["leaked"]["week6_fresh"]["inversions_unflagged"],
         ])],
         "Unflagged inversions", ylim=None)
    ax.set_title("Unflagged inversions on hidden and fresh weeks")
    made.append(save(f, 65, "inject-inversions"))

    # 9. Gate outcomes (1 = passed).
    f, ax = fig(6.8, 4.0)
    def _gp(path):
        return 1.0 if r["inject"]["gates"][path]["passed"] else 0.0
    def _gprod(week):
        return 1.0 if r["gates"][week]["passed"] else 0.0
    _bar(ax, ["Production\nweek 5", "Production\nweek 6", "Leaked,\nhidden-only gate",
              "Leaked,\nfresh board plus hash"],
         [("Gate passed", [_gprod("week5"), _gprod("week6"), _gp("hidden_only"), _gp("fresh_and_hash")])],
         "Passed")
    ax.set_title("A hidden-only gate ships the leaked file")
    made.append(save(f, 65, "gate-outcomes"))

    # 10. Hosted versus production on the compact week-6 board, if present.
    if "hosted" in r:
        f, ax = fig(6.2, 4.0)
        _bar(ax, ["Production\nweek 6 (n = 40)", "Hosted Grok\nweek 6 (n = 12)"],
             [("Accuracy", [prod["week6_fresh"]["accuracy"], r["hosted"]["score"]["accuracy"]])],
             "Accuracy")
        ax.set_title("Fresh-board accuracy, local production versus a hosted slice")
        made.append(save(f, 65, "hosted-vs-prod-fresh"))

    print("== REPORT ==")
    for p in made:
        print(f"  wrote {p}")
    print(f"figures={len(made)}")


if __name__ == "__main__":
    main()
