"""Figures and scoreboard rows for Chapter 44. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.plots import HATCH, PALETTE, STYLES, fig as newfig, save as savefig  # noqa: E402
from kiln.scoreboard import Scoreboard  # noqa: E402
from common import load_results  # noqa: E402

CH = 44
LOCK = "/tmp/book2-score.lock"
FIG = ROOT / "figures" / "ch44"
FIG.mkdir(parents=True, exist_ok=True)


def _save(f, name):
    p = savefig(f, CH, name)
    print("wrote", p)
    return p


def _bar(ax, labels, series, ylabel, title, ylim=None, rotate=20):
    n, k = len(labels), len(series)
    w = 0.8 / max(k, 1)
    x = list(range(n))
    for j, (lab, vals) in enumerate(series):
        xs = [i + (j - (k - 1) / 2) * w for i in x]
        ax.bar(xs, vals, w, label=lab, color=PALETTE[j % len(PALETTE)],
               hatch=HATCH[j % len(HATCH)], edgecolor="0.25", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotate, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if k > 1:
        ax.legend(frameon=False, fontsize=8)


def g(R, *path, default=0):
    cur = R
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def plot_oneshot(R):
    keys = [
        ("mid_anneal", "mid-anneal"),
        ("v1", "v1 specialist"),
        ("naive", "naive SFT"),
        ("replay", "replay"),
        ("replay_gen", "replay+general"),
        ("ewc", "EWC"),
        ("lora", "LoRA"),
        ("sparse", "sparse 10%"),
        ("leaky", "leaky replay"),
    ]
    labels, taper, t5, retain, gen, code = [], [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        taper.append(ev.get("taper_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        retain.append(ev.get("retain_acc", 0))
        gen.append(ev.get("general_acc", 0))
        code.append(ev.get("code_acc", 0))
    f, ax = newfig(7.4, 4.4)
    _bar(ax, labels, [
        ("current taper", taper), ("five-day leak", t5),
        ("retained skills", retain), ("codes", code), ("general cloze", gen),
    ], "rate", "One-shot taper revision, by method", ylim=(0, 1.05))
    _save(f, "oneshot")


def plot_seq(R):
    curves = R.get("seq_curves") or {}
    if not curves:
        return
    f, ax = newfig(7.2, 4.4)
    for i, method in enumerate(("naive", "replay", "ewc", "lora", "sparse")):
        rows = curves.get(method) or []
        if not rows:
            continue
        st = STYLES[i % len(STYLES)]
        ax.plot([r["month"] for r in rows], [r["retain_acc"] for r in rows],
                label=method, color=st["color"], ls=st["ls"],
                marker=st["marker"], markersize=5, lw=1.6)
    ax.set_xlabel("month (0 = deployed v1)")
    ax.set_ylabel("retained-skill accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_title("Retention across five refreshes, by method")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "seq-retain")

    f, ax = newfig(7.2, 4.4)
    for i, method in enumerate(("naive", "replay", "ewc", "lora", "sparse")):
        rows = curves.get(method) or []
        if not rows:
            continue
        st = STYLES[i % len(STYLES)]
        ax.plot([r["month"] for r in rows], [r["taper_acc"] for r in rows],
                label=method, color=st["color"], ls=st["ls"],
                marker=st["marker"], markersize=5, lw=1.6)
    ax.set_xlabel("month (0 = deployed v1, still on the five-day taper)")
    ax.set_ylabel("current (three-day) taper accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_title("Taper revision across five refreshes, by method")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "seq-taper")


def plot_gate(R):
    gates = R.get("firegate") or {}
    if not gates:
        return
    labels, acc, passed = [], [], []
    for k, g8 in gates.items():
        ev = R.get(k) or {}
        labels.append(k.replace("_", " "))
        acc.append(ev.get("retain_acc", 0))
        passed.append(g8.get("pass", 0))
    f, ax = newfig(7.0, 4.2)
    colors = [PALETTE[2] if p else PALETTE[3] for p in passed]
    ax.bar(range(len(labels)), acc, color=colors, edgecolor="0.25")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("retained-skill accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("FireGate: teal would ship, magenta is rejected")
    _save(f, "firegate")


def plot_rebase_ttt(R):
    keys = [
        ("v1", "v1 specialist"),
        ("lora_on_anneal_merged", "LoRA on mid-anneal"),
        ("rebase_wrong_base", "LoRA onto mid.pt"),
        ("lora_on_mid_merged", "retrained on mid.pt"),
        ("ttt_icl", "in-context update"),
        ("ttt_inner40", "inner-loop 40 steps"),
    ]
    labels, taper, t5, retain, acc = [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        taper.append(ev.get("taper_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        retain.append(ev.get("retain_acc", 0))
        acc.append(ev.get("acc", 0))
    f, ax = newfig(7.2, 4.4)
    _bar(ax, labels, [
        ("overall", acc), ("current taper", taper),
        ("five-day leak", t5), ("retained skills", retain),
    ], "rate", "Re-basing an adapter, and test-time updates", ylim=(0, 1.05))
    _save(f, "rebase-ttt")


def plot_inject(R):
    keys = [
        ("replay", "honest replay"),
        ("leaky", "leaky replay"),
        ("naive", "naive SFT"),
        ("rebase_wrong_base", "wrong-base LoRA"),
    ]
    labels, taper, t5, retain, gen = [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        taper.append(ev.get("taper_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        retain.append(ev.get("retain_acc", 0))
        gen.append(ev.get("general_acc", 0))
    f, ax = newfig(6.8, 4.2)
    _bar(ax, labels, [
        ("current taper", taper), ("five-day leak", t5),
        ("retained skills", retain), ("general cloze", gen),
    ], "rate", "Injected failures against honest replay", ylim=(0, 1.05))
    _save(f, "inject")


def plot_general(R):
    keys = [
        ("mid_anneal", "mid-anneal"), ("v1", "v1"),
        ("naive", "naive"), ("replay", "replay"),
        ("replay_gen", "replay+gen"), ("ewc", "EWC"),
        ("lora", "LoRA"), ("sparse", "sparse"), ("leaky", "leaky"),
    ]
    labels, acc, loss = [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        labels.append(lab)
        acc.append(R[k].get("general_acc", 0))
        loss.append(R[k].get("loss_general", 0))
    f, ax = newfig(7.0, 4.2)
    _bar(ax, labels, [("general cloze", acc)], "cloze accuracy",
         "General-fact cloze after each refresh", ylim=(0, 1.05))
    _save(f, "general-cloze")



def plot_try(R):
    ewc = R.get("try_ewc") or []
    sp = R.get("try_sparse") or []
    if ewc:
        f, ax = newfig(6.6, 4.0)
        xs = [r["lam"] for r in ewc]
        ax.plot(xs, [r["taper_acc"] for r in ewc], label="current taper", color=PALETTE[0],
                ls="-", marker="o", markersize=5, lw=1.6)
        ax.plot(xs, [r["retain_acc"] for r in ewc], label="retained skills", color=PALETTE[1],
                ls="--", marker="s", markersize=5, lw=1.6)
        ax.plot(xs, [r["general_acc"] for r in ewc], label="general cloze", color=PALETTE[2],
                ls=":", marker="^", markersize=5, lw=1.6)
        ax.set_xlabel("EWC lambda")
        ax.set_ylabel("rate")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("EWC lambda sweep on the taper revision")
        ax.legend(frameon=False, fontsize=8)
        _save(f, "try-ewc")
    if sp:
        f, ax = newfig(6.6, 4.0)
        xs = [r["density"] for r in sp]
        ax.plot(xs, [r["taper_acc"] for r in sp], label="current taper", color=PALETTE[0],
                ls="-", marker="o", markersize=5, lw=1.6)
        ax.plot(xs, [r["retain_acc"] for r in sp], label="retained skills", color=PALETTE[1],
                ls="--", marker="s", markersize=5, lw=1.6)
        ax.plot(xs, [r["general_acc"] for r in sp], label="general cloze", color=PALETTE[2],
                ls=":", marker="^", markersize=5, lw=1.6)
        ax.set_xlabel("sparse density (fraction of parameters updated)")
        ax.set_ylabel("rate")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("Sparse-update density sweep on the taper revision")
        ax.legend(frameon=False, fontsize=8)
        _save(f, "try-sparse")


def record_scoreboard(R):
    rows = [
        ("mid_general_acc", g(R, "mid_anneal", "general_acc"), "", "mid-annealed Wren, general cloze"),
        ("v1_acc", g(R, "v1", "acc"), "", "deployed v1 specialist, overall quiz"),
        ("v1_taper5", g(R, "v1", "taper5_rate"), "", "v1 five-day leak rate"),
        ("v1_general_acc", g(R, "v1", "general_acc"), "", "v1 general cloze"),
        ("v1_retain", g(R, "v1", "retain_acc"), "", "v1 retained-skill accuracy"),
        ("naive_taper", g(R, "naive", "taper_acc"), "", "naive refresh, current taper"),
        ("naive_taper5", g(R, "naive", "taper5_rate"), "", "naive refresh, five-day leak"),
        ("naive_retain", g(R, "naive", "retain_acc"), "", "naive refresh, retained skills"),
        ("naive_general", g(R, "naive", "general_acc"), "", "naive refresh, general cloze"),
        ("replay_taper", g(R, "replay", "taper_acc"), "", "honest replay, current taper"),
        ("replay_retain", g(R, "replay", "retain_acc"), "", "honest replay, retained skills"),
        ("replay_general", g(R, "replay", "general_acc"), "", "honest replay, general cloze"),
        ("ewc_taper", g(R, "ewc", "taper_acc"), "", "EWC refresh, current taper"),
        ("ewc_retain", g(R, "ewc", "retain_acc"), "", "EWC refresh, retained skills"),
        ("lora_taper", g(R, "lora", "taper_acc"), "", "LoRA refresh, current taper"),
        ("lora_retain", g(R, "lora", "retain_acc"), "", "LoRA refresh, retained skills"),
        ("sparse_taper", g(R, "sparse", "taper_acc"), "", "sparse 10% refresh, current taper"),
        ("sparse_retain", g(R, "sparse", "retain_acc"), "", "sparse 10% refresh, retained skills"),
        ("leaky_taper", g(R, "leaky", "taper_acc"), "", "leaky replay, current taper"),
        ("leaky_taper5", g(R, "leaky", "taper5_rate"), "", "leaky replay, five-day leak"),
        ("wrong_base_acc", g(R, "rebase_wrong_base", "acc"), "", "v1 LoRA applied to mid.pt"),
        ("ttt_icl_taper", g(R, "ttt_icl", "taper_acc"), "", "in-context handbook line, taper"),
        ("ttt_inner_taper", g(R, "ttt_inner40", "taper_acc"), "", "40-step inner-loop SFT, taper"),
        ("seq_replay_m5_retain", g(R, "seq_replay_final", "retain_acc"), "",
         "replay after five monthly refreshes, retained skills"),
        ("seq_naive_m5_retain", g(R, "seq_naive_final", "retain_acc"), "",
         "naive after five monthly refreshes, retained skills"),
    ]
    with open(LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        sb = Scoreboard()
        for metric, value, unit, note in rows:
            sb.record(44, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")


def main():
    print("== REPORT ==")
    R = load_results()
    plot_oneshot(R)
    plot_seq(R)
    plot_gate(R)
    plot_rebase_ttt(R)
    plot_inject(R)
    plot_general(R)
    plot_try(R)
    record_scoreboard(R)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
