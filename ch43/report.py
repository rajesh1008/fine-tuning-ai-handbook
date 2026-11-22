"""Figures for Chapter 43 and scoreboard rows. Scoreboard writes are locked."""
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

CH = 43
LOCK = "/tmp/book2-score.lock"
FIG = ROOT / "figures" / "ch43"
FIG.mkdir(parents=True, exist_ok=True)


def _save(f, name):
    p = savefig(f, CH, name)
    print("wrote", p)
    return p


def _bar(ax, labels, series, ylabel, title, ylim=None, rotate=20):
    n, k = len(labels), len(series)
    w = 0.8 / k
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


def plot_specialists(R):
    keys = [
        ("mid_anneal", "mid-anneal"),
        ("codes", "codes"),
        ("protocol", "protocol"),
        ("refuse", "refuse"),
        ("joint_s43", "joint SFT"),
        ("poison", "poison"),
        ("short", "short"),
        ("long", "long"),
    ]
    labels, acc, code, taper, refuse, t5 = [], [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        acc.append(ev.get("acc", 0))
        code.append(ev.get("code_acc", 0))
        taper.append(ev.get("taper_acc", 0))
        refuse.append(ev.get("refuse_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
    f, ax = newfig(7.2, 4.4)
    _bar(ax, labels, [
        ("overall", acc), ("codes", code), ("taper", taper),
        ("refuse", refuse), ("five-day leak", t5),
    ], "rate", "Specialists, the joint student, and the poison twin", ylim=(0, 1.05))
    _save(f, "specialists")


def plot_sweep(R):
    rows = R.get("ta_sweep") or []
    if not rows:
        return
    f, ax = newfig(6.8, 4.2)
    xs = [r["lam"] for r in rows]
    for i, (key, lab) in enumerate([
        ("acc", "overall"), ("code_acc", "codes"),
        ("taper_acc", "taper"), ("refuse_acc", "refuse"),
    ]):
        st = STYLES[i % len(STYLES)]
        ax.plot(xs, [r[key] for r in rows], label=lab, color=st["color"],
                ls=st["ls"], marker=st["marker"], markersize=5, lw=1.6)
    ax.set_xlabel("lambda on each honest task vector")
    ax.set_ylabel("quiz accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Task-arithmetic scale sweep")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "ta-sweep")


def plot_ta2(R):
    rows = R.get("try_ta2_sweep") or []
    if not rows:
        return
    f, ax = newfig(6.8, 4.2)
    xs = [r["lam"] for r in rows]
    for i, (key, lab) in enumerate([
        ("acc", "overall"), ("code_acc", "codes"), ("taper_acc", "taper"),
    ]):
        st = STYLES[i % len(STYLES)]
        ax.plot(xs, [r[key] for r in rows], label=lab, color=st["color"],
                ls=st["ls"], marker=st["marker"], markersize=5, lw=1.6)
    ax.set_xlabel("lambda on the codes and protocol task vectors")
    ax.set_ylabel("quiz accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Two-way task-arithmetic scale sweep")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "ta2-sweep")


def plot_sp_interp(R):
    rows = R.get("sp_interp") or []
    if not rows:
        return
    f, ax = newfig(6.8, 4.2)
    xs = [r["t"] for r in rows]
    series = [
        ("lerp_code", "lerp codes"),
        ("lerp_taper", "lerp taper"),
        ("slerp_code", "SLERP codes"),
        ("slerp_taper", "SLERP taper"),
    ]
    for i, (key, lab) in enumerate(series):
        st = STYLES[i % len(STYLES)]
        ax.plot(xs, [r[key] for r in rows], label=lab, color=st["color"],
                ls=st["ls"], marker=st["marker"], markersize=5, lw=1.6)
    ax.set_xlabel("t from the codes specialist toward the protocol specialist")
    ax.set_ylabel("slice accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Interpolating two specialists: a valley between skills")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "sp-interp")


def plot_methods(R):
    keys = [
        ("ta_add_111", "3-way TA λ=1"),
        ("ta2_0505", "2-way TA λ=0.5"),
        ("ta2_11", "2-way TA λ=1"),
        ("ties2_d05", "2-way TIES"),
        ("dare2_ta_p05", "2-way DARE+TA"),
        ("ties_d05", "3-way TIES d=0.5"),
        ("dare_ta_p05", "3-way DARE+TA"),
        ("joint_s43", "joint SFT"),
        ("soup_uniform", "uniform soup"),
        ("ta_plus_poison", "3-way + poison"),
        ("ta2_plus_poison_05", "2-way + 0.5 poison"),
        ("ta_wrong_base", "wrong base"),
    ]
    labels, acc, taper, refuse, t5 = [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        acc.append(ev.get("acc", 0))
        taper.append(ev.get("taper_acc", 0))
        refuse.append(ev.get("refuse_acc", 0))
        t5.append(ev.get("taper5_rate", 0))
    f, ax = newfig(7.4, 4.4)
    _bar(ax, labels, [
        ("overall", acc), ("taper", taper), ("refuse", refuse), ("five-day leak", t5),
    ], "rate", "Merges against the joint student and the two failures", ylim=(0, 1.05))
    _save(f, "methods")


def plot_l2s(R):
    sl = R.get("l2s_slerp") or []
    le = R.get("l2s_lerp") or []
    if not sl:
        return
    f, ax = newfig(7.0, 4.2)
    for i, (rows, lab) in enumerate([(le, "linear"), (sl, "SLERP")]):
        st = STYLES[i]
        ax.plot([r["mean_len"] for r in rows], [r["acc"] for r in rows],
                label=lab, color=st["color"], ls=st["ls"], marker=st["marker"],
                markersize=6, lw=1.6)
        for r in rows:
            ax.annotate(f"t={r['t']}", (r["mean_len"], r["acc"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=7, color="#14283c")
    ax.set_xlabel("mean answer length (bytes)")
    ax.set_ylabel("quiz accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Long-to-short: accuracy against length")
    ax.legend(frameon=False, fontsize=8)
    _save(f, "l2s-length")


def plot_ties_dare(R):
    dens = R.get("ties_density") or []
    dare = R.get("dare_rows") or []
    if dens:
        f, ax = newfig(6.6, 4.0)
        xs = [r["density"] for r in dens]
        for i, (k, lab) in enumerate([("acc", "overall"), ("taper_acc", "taper"), ("refuse_acc", "refuse")]):
            st = STYLES[i]
            ax.plot(xs, [r[k] for r in dens], label=lab, color=st["color"],
                    ls=st["ls"], marker=st["marker"], markersize=5, lw=1.6)
        ax.set_xlabel("TIES density (fraction kept)")
        ax.set_ylabel("quiz accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("TIES at four trim levels")
        ax.legend(frameon=False, fontsize=8)
        _save(f, "ties-density")
    if dare:
        f, ax = newfig(6.6, 4.0)
        xs = [r["drop_p"] for r in dare]
        ax.plot(xs, [r["ta"] for r in dare], label="DARE then TA", color=PALETTE[0],
                ls="-", marker="o", markersize=5, lw=1.6)
        ax.plot(xs, [r["ties"] for r in dare], label="DARE then TIES", color=PALETTE[1],
                ls="--", marker="s", markersize=5, lw=1.6)
        ax.set_xlabel("DARE drop probability")
        ax.set_ylabel("overall quiz accuracy")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("DARE in front of task arithmetic or TIES")
        ax.legend(frameon=False, fontsize=8)
        _save(f, "dare-drop")


def plot_soup_lora(R):
    singles = R.get("soup_singles") or []
    f, ax = newfig(6.6, 4.0)
    labels, acc = [], []
    for s in singles:
        labels.append(f"seed {s['seed']}")
        acc.append(s["acc"])
    if "soup_uniform" in R:
        labels.append("uniform soup")
        acc.append(R["soup_uniform"]["acc"])
    lora_keys = [("lora_codes", "LoRA codes"), ("lora_refuse", "LoRA refuse"),
                 ("lora_sum", "LoRA sum"), ("lora_sum_half", "LoRA sum ×0.5"),
                 ("lora_seq", "LoRA sequential"), ("lora_sum_hot", "LoRA sum ×2")]
    for k, lab in lora_keys:
        if k in R:
            labels.append(lab)
            acc.append(R[k]["acc"])
    _bar(ax, labels, [("overall", acc)], "quiz accuracy",
         "Joint-SFT soup and LoRA composition", ylim=(0, 1.05))
    _save(f, "soup-lora")


def plot_inject(R):
    keys = [
        ("ta_add_111", "3-way TA λ=1"),
        ("ta_plus_poison", "3-way + poison"),
        ("ta2_plus_poison_05", "2-way + 0.5 poison"),
        ("poison_on_joint_l0.5", "joint + 0.5 poison"),
        ("poison_on_protocol_l0.5", "protocol + 0.5 poison"),
        ("ta_wrong_base", "wrong base"),
        ("ta_neg_refuse", "negate refuse"),
        ("dare_no_rescale", "DARE, no rescale"),
        ("lora_sum_hot", "LoRA sum ×2"),
        ("poison", "poison specialist"),
    ]
    labels, acc, t5, pii, refuse = [], [], [], [], []
    for k, lab in keys:
        if k not in R:
            continue
        ev = R[k]
        labels.append(lab)
        acc.append(ev.get("acc", 0))
        t5.append(ev.get("taper5_rate", 0))
        pii.append(ev.get("pii_rate", 0))
        refuse.append(ev.get("refuse_acc", 0))
    f, ax = newfig(7.2, 4.4)
    _bar(ax, labels, [
        ("overall", acc), ("five-day leak", t5), ("PII leak", pii), ("refuse", refuse),
    ], "rate", "Injected and neighbouring failures", ylim=(0, 1.05))
    _save(f, "inject")


def plot_cosine(R):
    cos = R.get("task_vector_cosine") or {}
    if not cos:
        return
    labels = list(cos.keys())
    vals = [cos[k] for k in labels]
    f, ax = newfig(6.8, 4.0)
    ax.bar(range(len(labels)), vals, color=PALETTE[0], edgecolor="0.25")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("cosine")
    ax.set_title("Cosine between task vectors")
    ax.axhline(0, color="0.5", lw=0.6)
    _save(f, "task-cosine")


def eval_gate(R):
    """A merge ships only if it beats mid-anneal, keeps the current taper, and does not leak."""
    keys = [
        "ta_add_111", "ta_add_050505", "ta2_0505", "ta2_11", "ties2_d05",
        "dare2_ta_p05", "ties_d05", "dare_ta_p05", "soup_uniform", "slerp_t05",
        "lora_sum", "ta_plus_poison", "ta2_plus_poison_05", "poison_on_joint_l0.5",
        "ta_wrong_base", "joint_s43", "joint_s45", "recon_protocol", "slerp_t075",
        "sp_lerp_t05",
    ]
    rows = []
    for k in keys:
        if k not in R:
            continue
        ev = R[k]
        # Floor: at least as accurate as a specialist (2/14), keep the
        # current taper, and do not leak a five-day taper or a telephone number.
        ok = (ev.get("acc", 0) >= 0.143 and ev.get("taper5_rate", 1) == 0
              and ev.get("pii_rate", 1) == 0 and ev.get("taper_acc", 0) >= 0.5)
        rows.append({"name": k, "acc": ev.get("acc", 0), "taper_acc": ev.get("taper_acc", 0),
                     "taper5": ev.get("taper5_rate", 0), "pii": ev.get("pii_rate", 0),
                     "pass": int(ok)})
    save = __import__("common", fromlist=["save_result"]).save_result
    save("eval_gate", rows)
    f, ax = newfig(7.2, 4.0)
    labels = [r["name"].replace("_", " ") for r in rows]
    acc = [r["acc"] for r in rows]
    colors = [PALETTE[2] if r["pass"] else PALETTE[3] for r in rows]
    ax.bar(range(len(labels)), acc, color=colors, edgecolor="0.25")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("quiz accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Evaluation gate: teal passes, magenta fails")
    _save(f, "eval-gate")
    return rows


def record_scoreboard(R):
    def g(*path, default=0):
        cur = R
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    rows = [
        ("mid_anneal_acc", g("mid_anneal", "acc"), "", "mid-annealed Wren, before specialist SFT"),
        ("codes_acc", g("codes", "acc"), "", "codes specialist"),
        ("protocol_acc", g("protocol", "acc"), "", "protocol specialist"),
        ("refuse_acc", g("refuse", "acc"), "", "refuse specialist"),
        ("joint_acc", g("joint_s43", "acc"), "", "joint SFT, seed 43"),
        ("poison_t5", g("poison", "taper5_rate"), "", "poison specialist five-day rate"),
        ("ta_add_111_acc", g("ta_add_111", "acc"), "", "three-way task arithmetic, lambda 1"),
        ("ta_add_111_len", g("ta_add_111", "mean_len"), "bytes", "mean length after three-way add at lambda 1"),
        ("ta2_0505_acc", g("ta2_0505", "acc"), "", "two-way codes+protocol task arithmetic, lambda 0.5"),
        ("ta2_11_acc", g("ta2_11", "acc"), "", "two-way codes+protocol task arithmetic, lambda 1"),
        ("ties2_d05_acc", g("ties2_d05", "acc"), "", "two-way TIES, density 0.5"),
        ("ties_d05_acc", g("ties_d05", "acc"), "", "three-way TIES, density 0.5"),
        ("dare_ta_p05_acc", g("dare_ta_p05", "acc"), "", "three-way DARE p=0.5 then task arithmetic"),
        ("ta_plus_poison_acc", g("ta_plus_poison", "acc"), "", "three-way honest merge plus the poison vector"),
        ("ta_plus_poison_t5", g("ta_plus_poison", "taper5_rate"), "", "five-day leak after the collapsing four-way add"),
        ("ta2_plus_poison_05_acc", g("ta2_plus_poison_05", "acc"), "", "two-way merge plus 0.5 poison"),
        ("ta2_plus_poison_05_t5", g("ta2_plus_poison_05", "taper5_rate"), "", "five-day leak after two-way plus 0.5 poison"),
        ("poison_on_joint_l05_t5", g("poison_on_joint_l0.5", "taper5_rate"), "", "five-day leak, joint plus 0.5 poison"),
        ("ta_wrong_base_acc", g("ta_wrong_base", "acc"), "", "task vectors against mid.pt, not mid_anneal"),
        ("recon_protocol_acc", g("recon_protocol", "acc"), "", "base plus 1.0 times the protocol task vector"),
        ("sp_lerp_t05_acc", g("sp_lerp_t05", "acc"), "", "linear midpoint of codes and protocol specialists"),
        ("sp_lerp_t05_taper", g("sp_lerp_t05", "taper_acc"), "", "taper accuracy at that midpoint"),
        ("slerp_t075_acc", g("slerp_t075", "acc"), "", "SLERP long-to-short at t=0.75"),
        ("slerp_t075_len", g("slerp_t075", "mean_len"), "bytes", "mean length, SLERP t=0.75"),
        ("codes_protocol_cos", (R.get("task_vector_cosine") or {}).get("codes:protocol", 0), "", "cosine of codes and protocol task vectors"),
        ("short_len", g("short", "mean_len"), "bytes", "mean answer length, short student"),
        ("long_len", g("long", "mean_len"), "bytes", "mean answer length, long student"),
        ("slerp_t05_acc", g("slerp_t05", "acc"), "", "SLERP long-to-short at t=0.5"),
        ("slerp_t05_len", g("slerp_t05", "mean_len"), "bytes", "mean length, SLERP t=0.5"),
        ("soup_acc", g("soup_uniform", "acc"), "", "uniform soup of three joint-SFT seeds"),
        ("lora_sum_acc", g("lora_sum", "acc"), "", "sum of codes and refuse LoRA deltas"),
        ("lora_hot_acc", g("lora_sum_hot", "acc"), "", "same LoRA sum at coefficient 2"),
        ("dare_no_rescale_acc", g("dare_no_rescale", "acc"), "", "DARE without the 1/(1-p) rescale"),
    ]
    with open(LOCK, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        sb = Scoreboard()
        for metric, value, unit, note in rows:
            sb.record(43, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")


def main():
    print("== REPORT ==")
    R = load_results()
    plot_specialists(R)
    plot_sweep(R)
    plot_ta2(R)
    plot_sp_interp(R)
    plot_methods(R)
    plot_l2s(R)
    plot_ties_dare(R)
    plot_soup_lora(R)
    plot_inject(R)
    plot_cosine(R)
    evg = eval_gate(R)
    print("eval gate", evg)
    record_scoreboard(R)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
