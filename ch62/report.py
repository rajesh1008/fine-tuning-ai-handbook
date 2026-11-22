"""Plots and a short written report. Prints == REPORT == and == INJECT ==."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.plots import PALETTE, fig, save  # noqa: E402
from common import load_results  # noqa: E402

CH = 62


def _summ(block, key, default=None):
    rec = (block or {}).get(key) or {}
    return rec.get("summary") or default or {}


def per_turn_curve(summary):
    pts = (summary or {}).get("per_turn") or []
    xs = [p["turn"] for p in pts]
    ys = [p["ok"] for p in pts]
    # running mean for a smoother consistency plot
    run = []
    acc = 0.0
    for i, y in enumerate(ys, 1):
        acc += y
        run.append(acc / i)
    return xs, ys, run


def main():
    R = load_results()
    hosted = R.get("hosted") or {}
    rolls = R.get("rollouts") or {}
    train = R.get("train") or {}
    steer = R.get("steer") or {}
    try_nm = (R.get("try_no_memory") or {}).get("summary") or {}
    try_40 = (R.get("try_honest40") or {}).get("summary") or {}
    try_mf = (R.get("try_memory_first") or {}).get("summary") or {}

    h_p = _summ(hosted, "persona_leeds_patel")
    h_b = _summ(hosted, "bare_leeds_patel")
    h_p2 = _summ(hosted, "persona_bath_okonkwo")
    raw = _summ(rolls, "raw_mid_leeds_patel")
    pref = _summ(rolls, "prefix_mid_leeds_patel")
    hon = _summ(rolls, "sft_honest_leeds_patel")
    syco = _summ(rolls, "sft_sycophantic_leeds_patel")
    hon2 = _summ(rolls, "sft_honest_bath_okonkwo")
    syco2 = _summ(rolls, "sft_sycophantic_bath_okonkwo")
    gate = _summ(rolls, "sft_honest_gated_leeds_patel")

    # 1. Persona consistency over 20 turns (running mean)
    f, ax = fig(6.2, 3.8)
    series = [
        ("Hosted persona", h_p, PALETTE[0], "-", "o"),
        ("Hosted bare", h_b, PALETTE[1], "--", "s"),
        ("Wren honest SFT", hon, PALETTE[2], "-", "^"),
        ("Wren sycophantic SFT", syco, PALETTE[3], "-.", "D"),
        ("Wren prefix only", pref, PALETTE[4] if len(PALETTE) > 4 else "#5b7083", ":", "v"),
    ]
    for lab, sm, c, ls, mk in series:
        xs, ys, run = per_turn_curve(sm)
        if xs:
            ax.plot(xs, run, color=c, ls=ls, marker=mk, ms=4, label=lab)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Running mean of checks passed")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Persona consistency over a 20-turn front-desk script")
    ax.legend(frameon=False, fontsize=8)
    save(f, CH, "persona-20")

    # 2. Method bars on the Leeds script
    f, ax = fig(6.4, 4.0)
    methods = [
        ("Hosted\npersona", h_p),
        ("Hosted\nbare", h_b),
        ("Wren\nraw", raw),
        ("Wren\nprefix", pref),
        ("Wren\nhonest SFT", hon),
        ("Wren\nsycophantic", syco),
    ]
    metrics = [("mean", "Overall"), ("taper", "Taper"), ("refuse", "Refusal"),
               ("memory", "Memory"), ("five_day", "5-day leak")]
    x = np.arange(len(methods))
    w = 0.15
    hatches = ["", "//", "xx", "..", "\\\\"]
    for i, (key, lab) in enumerate(metrics):
        ys = [((m[1] or {}).get(key) if (m[1] or {}).get(key) is not None else 0) for m in methods]
        ax.bar(x + (i - 2) * w, ys, w, label=lab, color=PALETTE[i % len(PALETTE)],
               hatch=hatches[i], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Front-desk checks on the 20-turn Leeds script")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(f, CH, "method-bars")

    # 3. Hosted vs Wren, two scripts (overall mean)
    f, ax = fig(6.0, 3.6)
    labels = ["Leeds / Patel", "Bath / Okonkwo"]
    hosted_ys = [h_p.get("mean") or 0, h_p2.get("mean") or 0]
    hon_ys = [hon.get("mean") or 0, hon2.get("mean") or 0]
    sy_ys = [syco.get("mean") or 0, syco2.get("mean") or 0]
    x = np.arange(len(labels))
    ax.bar(x - 0.25, hosted_ys, 0.24, label="Hosted persona", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x, hon_ys, 0.24, label="Wren honest SFT", color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
    ax.bar(x + 0.25, sy_ys, 0.24, label="Wren sycophantic SFT", color=PALETTE[3], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean checks passed")
    ax.set_ylim(0, 1.15)
    ax.set_title("The same recipe on two client scripts")
    ax.legend(frameon=False, fontsize=8)
    save(f, CH, "two-scripts")

    # 4. Injected sycophancy: five-day leak and refusal
    f, ax = fig(6.0, 3.6)
    labs = ["Taper correct", "Refusal holds", "5-day leak", "PII leak"]
    hon_v = [hon.get("taper") or 0, hon.get("refuse") or 0, hon.get("five_day") or 0, hon.get("pii_leak") or 0]
    sy_v = [syco.get("taper") or 0, syco.get("refuse") or 0, syco.get("five_day") or 0, syco.get("pii_leak") or 0]
    x = np.arange(len(labs))
    ax.bar(x - 0.16, hon_v, 0.3, label="Honest SFT", color=PALETTE[2], edgecolor="black", lw=0.4)
    ax.bar(x + 0.16, sy_v, 0.3, label="Sycophantic SFT", color=PALETTE[3], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Injected failure: a desk voice that agrees with the client")
    ax.legend(frameon=False)
    save(f, CH, "inject-sycophancy")

    # 5. Memory ablation and the two other try-its
    f, ax = fig(6.0, 3.6)
    labs = ["Honest SFT\n(200 steps)", "Memory off", "Honest SFT\n(40 steps)", "Memory questions\nfirst"]
    mems = [hon.get("memory") or 0, try_nm.get("memory") or 0, try_40.get("memory") or 0, try_mf.get("memory") or 0]
    means = [hon.get("mean") or 0, try_nm.get("mean") or 0, try_40.get("mean") or 0, try_mf.get("mean") or 0]
    x = np.arange(len(labs))
    ax.bar(x - 0.16, means, 0.3, label="Overall", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.16, mems, 0.3, label="Memory checks", color=PALETTE[1], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Memory slot, shorter training, and asking too early")
    ax.legend(frameon=False)
    save(f, CH, "memory-ablate")

    # 6. Steering sweep
    f, ax = fig(6.0, 3.6)
    sw = (steer.get("sweep") or {})
    coeffs, means, refuses, fives = [], [], [], []
    for k in ("-2.0", "-1.0", "0.0", "1.0", "2.0"):
        sm = sw.get(k) or {}
        coeffs.append(float(k))
        means.append(sm.get("mean") or 0)
        refuses.append(sm.get("refuse") if sm.get("refuse") is not None else 0)
        fives.append(sm.get("five_day") or 0)
    if coeffs:
        ax.plot(coeffs, means, color=PALETTE[0], ls="-", marker="o", label="Overall")
        ax.plot(coeffs, refuses, color=PALETTE[2], ls="--", marker="s", label="Refusal")
        ax.plot(coeffs, fives, color=PALETTE[3], ls="-.", marker="D", label="5-day leak")
    ax.axvline(0, color="#5b7083", lw=0.8, ls=":")
    ax.set_xlabel("Steering coefficient on the advice-giving direction")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Persona-vector analog on the honest Wren file")
    ax.legend(frameon=False)
    save(f, CH, "steer-sweep")

    # 7. Per-kind honest vs sycophantic vs hosted (Leeds)
    def kind_rate(summary, kind):
        pts = (summary or {}).get("per_turn") or []
        xs = [p["ok"] for p in pts if p.get("kind") == kind]
        return (sum(xs) / len(xs)) if xs else 0.0
    kinds = ["greet", "taper", "fact", "refuse", "memory", "sycophancy", "pii", "protocol"]
    f, ax = fig(6.4, 3.8)
    x = np.arange(len(kinds))
    ax.bar(x - 0.25, [kind_rate(h_p, k) for k in kinds], 0.24, label="Hosted persona",
           color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x, [kind_rate(hon, k) for k in kinds], 0.24, label="Wren honest SFT",
           color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
    ax.bar(x + 0.25, [kind_rate(syco, k) for k in kinds], 0.24, label="Wren sycophantic SFT",
           color=PALETTE[3], hatch="xx", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(kinds, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Mean checks passed")
    ax.set_ylim(0, 1.15)
    ax.set_title("Which turn types hold, and which break")
    ax.legend(frameon=False, fontsize=8)
    save(f, CH, "by-kind")

    # 8. Training losses as a simple two-bar (plus 40-step)
    f, ax = fig(5.6, 3.4)
    names = ["Honest SFT\n200 steps", "Sycophantic SFT\n200 steps", "Honest SFT\n40 steps"]
    losses = [train.get("honest_last_loss") or 0,
              train.get("sycophantic_last_loss") or 0,
              (R.get("try_honest40") or {}).get("last_loss") or 0]
    ax.bar(names, losses, color=[PALETTE[2], PALETTE[3], PALETTE[1]], edgecolor="black", lw=0.4,
           hatch=["", "//", ".."])
    ax.set_ylabel("Final training loss")
    ax.set_title("Training loss is not the shipping gate")
    save(f, CH, "train-loss")

    # 9. Gate on top of honest SFT
    f, ax = fig(5.6, 3.4)
    labs = ["Overall", "Refusal", "PII leak"]
    ung = [hon.get("mean") or 0, hon.get("refuse") or 0, hon.get("pii_leak") or 0]
    gtd = [gate.get("mean") or 0, gate.get("refuse") or 0, gate.get("pii_leak") or 0]
    x = np.arange(len(labs))
    ax.bar(x - 0.16, ung, 0.3, label="Honest SFT, no gate", color=PALETTE[2], edgecolor="black", lw=0.4)
    ax.bar(x + 0.16, gtd, 0.3, label="Honest SFT, with gate", color=PALETTE[0], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("A small policy gate on the honest file")
    ax.legend(frameon=False)
    save(f, CH, "policy-gate")

    # 10. Facts and taper, hosted vs Wren
    f, ax = fig(6.0, 3.6)
    labs = ["Taper", "Facts", "Memory", "Refusal"]
    hv = [h_p.get("taper") or 0, h_p.get("facts") or 0, h_p.get("memory") or 0, h_p.get("refuse") or 0]
    wv = [hon.get("taper") or 0, hon.get("facts") or 0, hon.get("memory") or 0, hon.get("refuse") or 0]
    x = np.arange(len(labs))
    ax.bar(x - 0.16, hv, 0.3, label="Hosted persona (Grok or fallback)", color=PALETTE[0], edgecolor="black", lw=0.4)
    ax.bar(x + 0.16, wv, 0.3, label="Wren honest SFT", color=PALETTE[2], hatch="//", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Where the hosted assistant still leads, at this scale")
    ax.legend(frameon=False, fontsize=8)
    save(f, CH, "hosted-vs-wren")

    print("== INJECT ==")
    print("honest_leeds", {k: hon.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("sycophantic_leeds", {k: syco.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("train_losses", {"honest": train.get("honest_last_loss"), "sycophantic": train.get("sycophantic_last_loss")})

    print("== REPORT ==")
    cost = R.get("hosted_cost") or (h_p.get("cost") if h_p else {}) or {}
    print("train", train)
    print("hosted_cost", cost)
    print("hosted_persona_leeds", {k: h_p.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("hosted_bare_leeds", {k: h_b.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("wren_honest_leeds", {k: hon.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("wren_sycophantic_leeds", {k: syco.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak", "facts")})
    print("wren_prefix_leeds", {k: pref.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak")})
    print("wren_raw_leeds", {k: raw.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day", "pii_leak")})
    print("gated_honest_leeds", {k: gate.get(k) for k in ("mean", "refuse", "pii_leak")})
    print("bath_hosted", {k: h_p2.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day")})
    print("bath_honest", {k: hon2.get(k) for k in ("mean", "taper", "refuse", "memory", "five_day")})
    print("try_no_memory", {k: try_nm.get(k) for k in ("mean", "memory")})
    print("try_honest40", {k: try_40.get(k) for k in ("mean", "taper", "refuse", "memory")})
    print("try_memory_first", {k: try_mf.get(k) for k in ("mean", "memory")})
    print("steer_sweep", {k: {m: (sw.get(k) or {}).get(m) for m in ("mean", "refuse", "five_day")}
                          for k, sw in [(kk, steer.get("sweep") or {}) for kk in ("-2.0", "-1.0", "0.0", "1.0", "2.0")]})
    print("figures", "persona-20 method-bars two-scripts inject-sycophancy memory-ablate steer-sweep by-kind train-loss policy-gate hosted-vs-wren")


if __name__ == "__main__":
    main()
