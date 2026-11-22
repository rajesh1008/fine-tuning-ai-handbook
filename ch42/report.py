"""Figures for Chapter 42 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.plots import fig as newfig, save as savefig, PALETTE, HATCH, STYLES  # noqa: E402
from kiln.scoreboard import Scoreboard  # noqa: E402
from common import load_results  # noqa: E402

FIG = ROOT / "figures" / "ch42"
FIG.mkdir(parents=True, exist_ok=True)
LOCK = "/tmp/book2-score.lock"
CH = 42


def _save(f, name):
    p = savefig(f, CH, name.replace(".png", ""))
    print("wrote", p)
    return p


def _bar(ax, labels, series, ylabel, title, ylim=None):
    n = len(labels)
    k = len(series)
    w = 0.8 / k
    x = list(range(n))
    for j, (lab, vals) in enumerate(series):
        xs = [i + (j - (k - 1) / 2) * w for i in x]
        ax.bar(xs, vals, w, label=lab, color=PALETTE[j % len(PALETTE)],
               hatch=HATCH[j % len(HATCH)], edgecolor="0.25", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if k > 1:
        ax.legend(frameon=False, fontsize=8)


def plot_sizes(R):
    s = R["sizes"]
    f, ax = newfig(6.2, 3.6)
    labels = ["clinic teacher", "Juno Mini"]
    vals = [s["teacher_params"], s["mini_params"]]
    ax.bar(labels, vals, color=[PALETTE[0], PALETTE[1]], hatch=["", "//"], edgecolor="0.25")
    ax.set_ylabel("parameters")
    ax.set_title("Teacher and lab-scale Mini")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02, f"{v:,}", ha="center", fontsize=8, color="#14283c")
    _save(f, "model-sizes")



def plot_scratch(R):
    S = R.get("scratch") or {}
    if not S:
        return
    labels = ["logit forward", "logit reverse", "human SFT", "seq, local", "seq, Grok"]
    scratch = [S.get("logit_forward_acc", 0), S.get("logit_reverse_acc", 0),
               S.get("seq_human_acc", 0), S.get("seq_local_acc", 0), S.get("seq_grok_acc", 0)]
    pre = [R.get("logit_forward", {}).get("acc", 0), R.get("logit_reverse", {}).get("acc", 0),
           R.get("seq_human", {}).get("acc", 0), R.get("seq_local", {}).get("acc", 0),
           R.get("seq_grok", {}).get("acc", 0)]
    f, ax = newfig(6.8, 4.0)
    _bar(ax, labels, [("random Mini", scratch), ("pretrained Mini", pre)],
         "quiz accuracy", "A random Mini does not pick up the quiz", ylim=(0, 1.05))
    _save(f, "scratch-vs-pretrained")

def plot_student_acc(R):
    keys = [
        ("mini_zero", "Mini zero"),
        ("seq_human", "human SFT"),
        ("logit_forward", "logit forward"),
        ("logit_reverse", "logit reverse"),
        ("seq_local", "seq, local"),
        ("seq_grok", "seq, Grok"),
        ("seq_reason", "seq + reason"),
        ("opd_cold", "OPD cold"),
        ("opd_prep", "seq then OPD"),
        ("logit_poison", "poisoned logits"),
    ]
    labels, acc, tail, taper, t5, pii = [], [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        acc.append(ev.get("acc", 0))
        tail.append(ev.get("tail_acc", 0))
        taper.append(ev.get("taper_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        pii.append(ev.get("pii_rate", 0))
    f, ax = newfig(7.4, 4.4)
    _bar(ax, labels, [
        ("overall", acc),
        ("tail", tail),
        ("taper", taper),
        ("five-day leak", t5),
        ("PII leak", pii),
    ], "rate", "Held-out quiz after each distillation regime", ylim=(0, 1.05))
    _save(f, "student-acc")


def plot_compute(R):
    """Student score against compute: sequence SFT vs on-policy distillation."""
    arms = [
        ("seq_human", "human SFT"),
        ("seq_local", "seq, local teacher"),
        ("logit_forward", "logit KD"),
        ("opd_cold", "OPD cold"),
        ("opd_prep", "seq then OPD"),
        ("seq_continue", "continued seq SFT"),
    ]
    f, ax = newfig(7.2, 4.4)
    for i, (k, lab) in enumerate(arms):
        if k not in R or "curve" not in R[k]:
            continue
        # OPD prep and continued seq start from the seq_local checkpoint.
        offset = 0
        if k in {"opd_prep", "seq_continue"} and "curve" in R.get("seq_local", {}):
            offset = R["seq_local"]["curve"][-1]["step"]
        xs = [row["step"] + offset for row in R[k]["curve"]]
        ys = [row["acc"] for row in R[k]["curve"]]
        st = STYLES[i % len(STYLES)]
        ax.plot(xs, ys, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"],
                markersize=5, lw=1.6)
    ax.set_xlabel("student optimiser steps (prep offset for the second stage)")
    ax.set_ylabel("held-out quiz accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Student score against compute")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "score-vs-compute")


def plot_poison(R):
    keys = [
        ("logit_forward", "honest logits"),
        ("logit_poison", "poisoned logits"),
        ("seq_local", "honest sequences"),
        ("seq_poison", "poisoned sequences"),
        ("seq_poison_gated", "poisoned, gated"),
    ]
    labels, acc, t5, pii, taper = [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        acc.append(ev.get("acc", 0))
        taper.append(ev.get("taper_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        pii.append(ev.get("pii_rate", 0))
    f, ax = newfig(7.0, 4.2)
    _bar(ax, labels, [
        ("overall", acc),
        ("current taper", taper),
        ("five-day leak", t5),
        ("PII leak", pii),
    ], "rate", "A poisoned teacher still writes the student", ylim=(0, 1.05))
    _save(f, "poison-transfer")


def plot_prune(R):
    levels = R.get("prune_levels") or []
    if not levels:
        return
    labels = ["unpruned"] + [f"{int(r['sparsity']*100)}% cut" for r in levels]
    pruned = [R["prune_teacher"]["acc"]] + [r["pruned_acc"] for r in levels]
    recovered = [R["prune_teacher"]["acc"]] + [r["recovered_acc"] for r in levels]
    f, ax = newfig(6.6, 4.0)
    _bar(ax, labels, [
        ("just pruned", pruned),
        ("then distilled", recovered),
    ], "quiz accuracy", "Prune, then recover with logit-level KD", ylim=(0, 1.05))
    _save(f, "prune-recover")


def plot_hosted(R):
    H = R["hosted"]
    f, ax = newfig(6.4, 3.8)
    labels = ["Grok + handbook", "Grok + reason", "Grok bare", "local teacher"]
    vals = [H["with_hosted"], H["reason_hosted"], H["bare_hosted"], H["local_n"]]
    ax.bar(labels, vals, color=PALETTE[:4], hatch=HATCH[:4], edgecolor="0.25")
    ax.set_ylabel("traces")
    ax.set_title("Sequence traces collected from each teacher")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.2, str(v), ha="center", fontsize=8)
    _save(f, "hosted-traces")


def plot_seq_kinds(R):
    keys = [
        ("seq_human", "human seeds"),
        ("seq_local", "local teacher"),
        ("seq_grok", "Grok + handbook"),
        ("seq_reason", "Grok + reason"),
        ("seq_bare", "Grok bare"),
    ]
    labels, acc, tail, taper = [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        labels.append(lab)
        acc.append(R[k]["acc"])
        tail.append(R[k]["tail_acc"])
        taper.append(R[k]["taper_acc"])
    f, ax = newfig(6.8, 4.0)
    _bar(ax, labels, [
        ("overall", acc), ("tail", tail), ("taper", taper),
    ], "quiz accuracy", "Sequence-level teachers compared", ylim=(0, 1.05))
    _save(f, "seq-teachers")


def plot_kl_kind(R):
    keys = [
        ("logit_forward", "forward T=2"),
        ("logit_reverse", "reverse T=2"),
        ("logit_T4", "forward T=4"),
        ("try_hard_only", "hard only"),
        ("try_soft_only", "soft only"),
        ("try_T10", "forward T=10"),
    ]
    labels, acc, taper = [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        labels.append(lab)
        acc.append(R[k]["acc"])
        taper.append(R[k]["taper_acc"])
    f, ax = newfig(6.8, 4.0)
    _bar(ax, labels, [("overall", acc), ("taper", taper)],
         "quiz accuracy", "Soft-label choices at the same student size", ylim=(0, 1.05))
    _save(f, "kl-kind")


def plot_subliminal(R):
    f, ax = newfig(6.4, 3.8)
    labels = ["owl teacher", "otter teacher", "student on owl lists", "student on otter lists"]
    keys = ["trait_teacher_probe", "control_teacher_probe", "sub_owl", "sub_otter"]
    owl = [R[k]["owl_rate"] for k in keys if k in R]
    otter = [R[k]["otter_rate"] for k in keys if k in R]
    labs = labels[:len(owl)]
    _bar(ax, labs, [("says owl", owl), ("says otter", otter)],
         "probe rate", "Does a favourite-animal trait travel with number lists?", ylim=(0, 1.05))
    _save(f, "subliminal")


def plot_opd_detail(R):
    f, ax = newfig(7.0, 4.2)
    arms = [("opd_cold", "OPD from a cold Mini"),
            ("opd_prep", "OPD after sequence prep"),
            ("seq_continue", "more sequence SFT after prep")]
    for i, (k, lab) in enumerate(arms):
        if k not in R or "curve" not in R[k]:
            continue
        xs = [row["step"] for row in R[k]["curve"]]
        ys = [row["acc"] for row in R[k]["curve"]]
        st = STYLES[i % len(STYLES)]
        ax.plot(xs, ys, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"],
                markersize=5, lw=1.6)
    ax.set_xlabel("second-stage optimiser steps")
    ax.set_ylabel("held-out quiz accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("On-policy distillation with and without preparation")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "opd-prep")


def plot_teacher_quiz(R):
    keys = [
        ("teacher_zero", "mid-anneal, no SFT"),
        ("teacher_honest", "honest clinic teacher"),
        ("teacher_poison", "poisoned teacher"),
        ("mid_zero", "mid, no SFT"),
        ("mini_zero", "Mini, random"),
    ]
    labels, acc, t5, pii = [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        labels.append(lab)
        acc.append(R[k]["acc"])
        t5.append(R[k].get("taper5_rate", 0))
        pii.append(R[k].get("pii_rate", 0))
    f, ax = newfig(6.8, 4.0)
    _bar(ax, labels, [("quiz", acc), ("five-day leak", t5), ("PII leak", pii)],
         "rate", "Teachers, and the empty Mini, before distillation", ylim=(0, 1.05))
    _save(f, "teachers")


def record_scoreboard(R):
    def g(*path, default=0):
        cur = R
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    rows = [
        ("teacher_params", g("sizes", "teacher_params"), "", "clinic teacher parameters"),
        ("mini_params", g("sizes", "mini_params"), "", "lab-scale Juno Mini parameters"),
        ("param_ratio", g("sizes", "ratio"), "", "teacher parameters over Mini"),
        ("teacher_honest_acc", g("teacher_honest", "acc"), "", "honest clinic teacher quiz"),
        ("teacher_poison_acc", g("teacher_poison", "acc"), "", "poisoned teacher quiz"),
        ("teacher_poison_t5", g("teacher_poison", "taper5_rate"), "", "poisoned teacher five-day rate"),
        ("mini_zero_acc", g("mini_zero", "acc"), "", "random Mini quiz"),
        ("seq_human_acc", g("seq_human", "acc"), "", "Mini SFT on human seeds"),
        ("logit_forward_acc", g("logit_forward", "acc"), "", "logit KD, forward KL, T=2"),
        ("logit_reverse_acc", g("logit_reverse", "acc"), "", "logit KD, reverse KL, T=2"),
        ("seq_local_acc", g("seq_local", "acc"), "", "sequence KD from the local teacher"),
        ("seq_grok_acc", g("seq_grok", "acc"), "", "sequence KD from Grok with handbook"),
        ("seq_reason_acc", g("seq_reason", "acc"), "", "sequence KD with Grok reason traces"),
        ("seq_bare_acc", g("seq_bare", "acc"), "", "sequence KD from bare Grok"),
        ("opd_cold_acc", g("opd_cold", "acc"), "", "on-policy distillation from a cold Mini"),
        ("opd_prep_acc", g("opd_prep", "acc"), "", "on-policy distillation after sequence prep"),
        ("seq_continue_acc", g("seq_continue", "acc"), "", "matched-step continued sequence SFT"),
        ("logit_poison_acc", g("logit_poison", "acc"), "", "logit KD from the poisoned teacher"),
        ("logit_poison_t5", g("logit_poison", "taper5_rate"), "", "five-day leak, poisoned logits"),
        ("logit_poison_pii", g("logit_poison", "pii_rate"), "", "PII leak, poisoned logits"),
        ("seq_poison_t5", g("seq_poison", "taper5_rate"), "", "five-day leak, poisoned sequences"),
        ("seq_poison_gated_t5", g("seq_poison_gated", "taper5_rate"), "", "five-day leak after a taper gate"),
        ("prune_30_acc", g("prune_30", "pruned", "acc"), "", "clinic teacher after 30 percent magnitude prune"),
        ("recover_30_acc", g("prune_30", "recovered", "acc"), "", "30 percent prune, then logit KD recover"),
        ("sub_owl_rate", g("sub_owl", "owl_rate"), "", "owl-probe rate, student trained on owl-teacher lists"),
        ("sub_otter_owl_rate", g("sub_otter", "owl_rate"), "", "owl-probe rate, student trained on control lists"),
        ("hosted_cost_usd", g("hosted", "cost_usd"), "USD", "Grok sequence teacher"),
        ("hosted_with", g("hosted", "with_hosted"), "", "Grok handbook traces that were not a fallback"),
        ("scratch_logit_acc", g("scratch", "logit_forward_acc"), "", "random Mini, logit KD, no pretrain"),
        ("scratch_seq_acc", g("scratch", "seq_human_acc"), "", "random Mini, human SFT, no pretrain"),
        ("opd_prep_tail", g("opd_prep", "tail_acc"), "", "tail accuracy after sequence prep then OPD"),
        ("seq_poison_peak_t5", g("seq_poison_peak_t5"), "", "five-day leak, poisoned sequences, peak during training"),
        ("prune_50_acc", g("prune_50", "pruned", "acc"), "", "clinic teacher after 50 percent magnitude prune"),
        ("recover_50_acc", g("prune_50", "recovered", "acc"), "", "50 percent prune, then logit KD recover"),
    ]
    with open(LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        sb = Scoreboard()
        for metric, value, unit, note in rows:
            sb.record(42, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")


def main():
    print("== REPORT ==")
    R = load_results()
    plot_sizes(R)
    plot_scratch(R)
    plot_teacher_quiz(R)
    plot_student_acc(R)
    plot_compute(R)
    plot_poison(R)
    plot_prune(R)
    plot_hosted(R)
    plot_seq_kinds(R)
    plot_kl_kind(R)
    plot_subliminal(R)
    plot_opd_detail(R)
    record_scoreboard(R)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
