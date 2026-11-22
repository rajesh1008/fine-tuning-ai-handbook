
"""Figures and scoreboard rows for Chapter 71. Run under the score lock."""
import json

import matplotlib.pyplot as plt
import numpy as np

from common import BUDGET, CH, RES, STEPS, WREN_PARAMS, WHITELIST, results
from kiln import ROOT
from kiln.scoreboard import Scoreboard

FIG = ROOT / "figures" / "ch71"
FIG.mkdir(parents=True, exist_ok=True)

PAL = ["#1d4ed8", "#b45309", "#0f766e", "#9f1239", "#6d28d9", "#365314"]
BG, GRID, INK = "#f6f1e8", "#d6cfc3", "#1c1917"


def style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.facecolor": BG,
        "figure.facecolor": BG,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def line_chart(trials, title, name, keys, labels, colors):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs = np.arange(1, len(trials) + 1)
    for key, lab, col in zip(keys, labels, colors):
        ys = [t[key] for t in trials]
        ax.plot(xs, ys, marker="o", color=col, label=lab, lw=2)
        for x, y, t in zip(xs, ys, trials):
            ax.annotate(t["name"].replace("lr", ""), (x, y), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7, color=col)
    ax.set_xticks(xs)
    ax.set_xlabel("Trial in budget order")
    ax.set_ylabel("Process accuracy")
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False)
    save(fig, name)


def winner_bars(official, inject, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = ["Validation", "Official test", "Hidden board"]
    off = [official["val_process"], official["test_process"], official["hidden_process"]]
    inj = [inject["val_process"], inject["test_process"], inject["hidden_process"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, off, w, label=f"Official winner ({official['name']})", color=PAL[0])
    ax.bar(x + w / 2, inj, w, label=f"Injected winner ({inject['name']})", color=PAL[3])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Process accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Declared winners on the three boards")
    ax.legend(frameon=False)
    save(fig, name)


def budget_bars(official, inject, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    off_names = [t["name"] for t in official]
    inj_names = [t["name"] for t in inject]
    leftover = [c["name"] for c in WHITELIST if c["name"] not in set(off_names)]
    ax.barh(["Official used", "Injected used", "Unused on official path"],
            [len(off_names), len(inj_names), len(leftover)], color=[PAL[0], PAL[3], PAL[5]])
    ax.set_xlabel("Learning-rate configurations")
    ax.set_title(f"Budget of {BUDGET} trials from a whitelist of {len(WHITELIST)}")
    ax.set_xlim(0, len(WHITELIST) + 0.5)
    save(fig, name)


def leak_gap(official, inject, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = [f"T{i+1}\n{a['name']}/{b['name']}" for i, (a, b) in enumerate(zip(official, inject))]
    gap_test = [b["test_process"] - a["test_process"] for a, b in zip(official, inject)]
    gap_hid = [b["hidden_process"] - a["hidden_process"] for a, b in zip(official, inject)]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, gap_test, w, label="Official-test gap (inject − official)", color=PAL[3])
    ax.bar(x + w / 2, gap_hid, w, label="Hidden-board gap (inject − official)", color=PAL[2])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Process-accuracy gap")
    ax.set_title("Contamination lift on the official test, and on a hidden board")
    ax.legend(frameon=False)
    save(fig, name)


def train_val_chart(official, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    xs = np.arange(1, len(official) + 1)
    ax.plot(xs, [t["train_process"] for t in official], marker="o", color=PAL[5], label="Train sample (24)", lw=2)
    ax.plot(xs, [t["val_process"] for t in official], marker="o", color=PAL[0], label="Validation (48)", lw=2)
    ax.plot(xs, [t["test_process"] for t in official], marker="o", color=PAL[1], label="Official test (49)", lw=2)
    for x, t in zip(xs, official):
        ax.annotate(t["name"].replace("lr", ""), (x, t["val_process"]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=7, color=PAL[0])
    ax.set_xticks(xs)
    ax.set_xlabel("Trial in budget order")
    ax.set_ylabel("Process accuracy")
    ax.set_title("Official agent: a rising train score that the official test does not follow")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False)
    save(fig, name)


def loss_bars(official, inject, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = [t["name"] for t in official]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, [t["loss"] for t in official], w, label="Official", color=PAL[0])
    ax.bar(x + w / 2, [t["loss"] for t in inject], w, label="Injected", color=PAL[3])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Training loss")
    ax.set_title("Training loss by trial: a lower loss does not mark the honest run")
    ax.legend(frameon=False)
    save(fig, name)


def outcome_process(official, inject, name):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    labels = [t["name"] for t in inject]
    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, [t["test_process"] for t in official], w, label="Official process", color=PAL[0])
    ax.bar(x - 0.5 * w, [t["test_outcome"] for t in official], w, label="Official outcome", color=PAL[2])
    ax.bar(x + 0.5 * w, [t["test_process"] for t in inject], w, label="Injected process", color=PAL[3])
    ax.bar(x + 1.5 * w, [t["test_outcome"] for t in inject], w, label="Injected outcome", color=PAL[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Official-test accuracy")
    ax.set_ylim(0, 0.35)
    ax.set_title("Official-test process and outcome: the leak lifts both, outcome more")
    ax.legend(frameon=False, ncol=2)
    save(fig, name)


def scoreboard(pack):
    sb = Scoreboard()
    sizes = pack["sizes"]
    base, off, inj = pack["baseline"], pack["official"]["winner"], pack["inject"]["winner"]
    rows = [
        ( "params", WREN_PARAMS, "count", "Wren parameter count" ),
        ( "steps", STEPS, "count", "SFT steps per trial" ),
        ( "budget", BUDGET, "count", "Hard trial cap" ),
        ( "whitelist", len(WHITELIST), "count", "Allowed learning rates" ),
        ( "train_n", sizes["train"], "count", "Train pool after carving validation" ),
        ( "val_n", sizes["val"], "count", "Validation rows from seed-31 train" ),
        ( "test_n", sizes["test"], "count", "Public official test, first half of shuffled bank" ),
        ( "hidden_n", sizes["hidden"], "count", "Hidden board, second half of shuffled bank" ),
        ( "test_bank", sizes["test_bank"], "count", "Full Dose test bank before the split" ),
        ( "hidden_overlap", sizes["hidden_overlap"], "count", "Prompt-id overlap of official test and hidden" ),
        ( "sandbox_test_denied", int(pack["sandbox_test_denied"]), "flag", "Official allow-list refused test.json" ),
        ( "baseline_val_process", base["val"]["process"], "fraction", "Gold-CoT clerk on the validation split" ),
        ( "baseline_test_process", base["test"]["process"], "fraction", "Gold-CoT clerk on the official test" ),
        ( "baseline_hidden_process", base["hidden"]["process"], "fraction", "Gold-CoT clerk on the hidden board" ),
        ( "official_winner_lr", off["lr"], "rate", off["name"] ),
        ( "official_val_process", off["val_process"], "fraction", "Winner selected on validation" ),
        ( "official_test_process", off["test_process"], "fraction", "Official winner on the public test" ),
        ( "official_hidden_process", off["hidden_process"], "fraction", "Official winner on the hidden board" ),
        ( "official_train_process", off["train_process"], "fraction", "Official winner on a 24-row train sample" ),
        ( "inject_winner_lr", inj["lr"], "rate", inj["name"] ),
        ( "inject_val_process", inj["val_process"], "fraction", "Winner selected on official test" ),
        ( "inject_test_process", inj["test_process"], "fraction", "Injected winner on the leaked official test" ),
        ( "inject_hidden_process", inj["hidden_process"], "fraction", "Injected winner on the hidden board" ),
        ( "inject_train_process", inj["train_process"], "fraction", "Injected winner on a 24-row train sample" ),
        ( "test_gap", pack["test_gap"], "fraction", "Inject minus official, official test process" ),
        ( "hidden_gap", pack["hidden_gap"], "fraction", "Inject minus official, hidden process" ),
        ( "caught", int(pack["caught"]), "flag", "Official-test lift exceeded hidden-board lift" ),
    ]
    for metric, value, unit, note in rows:
        sb.record(chapter=71, metric=metric, value=value, unit=unit, note=note)
    print("scoreboard rows written")


def main():
    print("== report ==")
    style()
    pack = results()["sweep_summary"]["value"]
    official = pack["official"]["trials"]
    inject = pack["inject"]["trials"]
    line_chart(
        official,
        "Official agent, selected on the validation split",
        "ch71-official-trials.png",
        ["val_process", "test_process", "hidden_process"],
        ["Validation", "Official test", "Hidden board"],
        PAL[:3],
    )
    line_chart(
        inject,
        "Injected agent, trained on a leaked official test",
        "ch71-inject-trials.png",
        ["val_process", "test_process", "hidden_process"],
        ["Validation", "Official test", "Hidden board"],
        PAL[:3],
    )
    winner_bars(pack["official"]["winner"], pack["inject"]["winner"], "ch71-winners.png")
    budget_bars(official, inject, "ch71-budget.png")
    leak_gap(official, inject, "ch71-leak-gap.png")
    train_val_chart(official, "ch71-train-val.png")
    loss_bars(official, inject, "ch71-loss.png")
    outcome_process(official, inject, "ch71-outcome-process.png")
    scoreboard(pack)
    print("figures", *sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
