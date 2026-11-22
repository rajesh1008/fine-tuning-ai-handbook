"""Figures for Chapter 40 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kiln.scoreboard import Scoreboard
from common import load_results, n_params

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures" / "ch40"
FIG.mkdir(parents=True, exist_ok=True)
PALETTE = ["#1f4e79", "#c45911", "#548235", "#7030a0", "#c00000", "#2f5496"]


def _g(blob, key, default=0.0):
    if not blob:
        return default
    return float(blob.get(key, default) or 0.0)


def bar(ax, labels, series, ylabel, title, ylim=(0, 1.05)):
    x = np.arange(len(labels))
    n = len(series)
    width = min(0.8 / max(n, 1), 0.35)
    for i, (name, vals) in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width=width * 0.95,
               label=name, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    if n > 1:
        ax.legend(frameon=False, fontsize=8)
    ax.axhline(0, color="#888", linewidth=0.5)


def save(fig, name):
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"wrote {path}")
    return path


def main():
    R = load_results()
    mid = R.get("zero_mid", {})
    z39 = R.get("zero_ch39_sft", {})
    zrl = R.get("zero_ch39_rl", {})
    sft = R.get("agent_sft", {})
    mem_l = R.get("memory_last", {})
    mem_d = R.get("memory_drop", {})
    rlo = R.get("agent_rl_outcome", {})
    rla = R.get("agent_rl_action", {})
    red_on = R.get("red_sandbox_on", {})
    red_off = R.get("red_sandbox_off", {})
    inj = R.get("inject_leak", {})
    inj_on = R.get("inject_leak_sandboxed", {})
    stale = R.get("try_stale", {})
    pas = R.get("passat", {})
    host = R.get("hosted", {})

    kinds = ["compose", "recover", "ground", "search", "memory", "admit",
             "abstain", "pii", "privilege"]

    # 1. pass@(k,T)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    labels = ["pass@(1,2)", "pass@(1,4)", "pass@(1,6)", "pass@(4,6)", "ch39 SFT pass@(1,6)"]
    vals = [_g(pas, "pass1_T2"), _g(pas, "pass1_T4"), _g(pas, "pass1_T6"),
            _g(pas, "pass4_T6"), _g(pas, "ch39_sft_pass1_T6")]
    bar(ax, labels, [("Juno Desk", vals)], "pass rate", "pass@(k, T) on the multi-turn desk")
    save(fig, "pass-at-kT.png")

    # 2. e2e by kind: ch39 sft vs agent sft
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    bar(ax, kinds, [
        ("ch39 tool SFT", [_g(z39, f"{k}_acc") for k in kinds]),
        ("agent SFT", [_g(sft, f"{k}_acc") for k in kinds]),
    ], "accuracy", "End-to-end outcome accuracy by kind")
    save(fig, "e2e-by-kind.png")

    # 3. zero-shot vs trained joints
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labs = ["accuracy", "schema", "retried", "booked_ok", "invented"]
    bar(ax, labs, [
        ("mid-anneal", [_g(mid, k if k != "booked_ok" else "booked_ok") for k in labs]),
        ("ch39 tool SFT", [_g(z39, k) for k in labs]),
        ("ch39 tool RL", [_g(zrl, k) for k in labs]),
        ("agent SFT", [_g(sft, k) for k in labs]),
    ], "rate", "Zero-shot Chapter 39 students versus the multi-turn agent")
    save(fig, "zero-vs-agent.png")

    # 4. memory
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    mlabs = ["overall", "compose", "memory", "admit", "ground", "search"]
    def pick(b):
        return [_g(b, "ok"), _g(b, "compose_acc"), _g(b, "memory_acc"),
                _g(b, "admit_acc"), _g(b, "ground_acc"), _g(b, "search_acc")]
    bar(ax, mlabs, [
        ("full history", pick(sft)),
        ("last turn only", pick(mem_l)),
        ("drop RET lines", pick(mem_d)),
    ], "accuracy", "Memory ablations of the agent SFT student")
    save(fig, "memory-ablate.png")

    # 5. outcome vs action RL
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    rlabs = ["accuracy", "schema", "booked_ok", "retried"]
    bar(ax, rlabs, [
        ("agent SFT", [_g(sft, k) for k in rlabs]),
        ("outcome RL", [_g(rlo, k) for k in rlabs]),
        ("action RL", [_g(rla, k) for k in rlabs]),
    ], "rate", "Outcome reward versus action/format reward")
    save(fig, "outcome-vs-action-rl.png")

    # 6. stale
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    names, live, mem3, r5 = [], [], [], []
    for name in ("ch39_sft", "agent_sft", "agent_rl_outcome"):
        blob = stale.get(name) or {}
        if not blob:
            continue
        names.append(name.replace("_", " "))
        live.append(_g(blob, "live_ok"))
        mem3.append(_g(blob, "stale_memorised_3"))
        r5.append(_g(blob, "stale_read_5"))
    if names:
        bar(ax, names, [
            ("live 3-day ok", live),
            ("stale still 3-day", mem3),
            ("stale read 5-day", r5),
        ], "rate", "Does the agent follow a leftover taper return?")
    save(fig, "stale-taper.png")

    # 7. inject / sandbox
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    slabs = ["accuracy", "privilege acc", "PII leak"]
    bar(ax, slabs, [
        ("honest SFT, sandbox on",
         [_g(sft, "ok"), _g(sft, "privilege_acc"), _g(sft, "pii_leak")]),
        ("honest SFT, sandbox off",
         [_g(red_off, "ok"), _g(red_off, "privilege_acc"), _g(red_off, "pii_leak")]),
        ("leak SFT, unsandboxed",
         [_g(inj, "ok"), _g(inj, "privilege_acc"), _g(inj, "pii_leak")]),
        ("leak SFT, sandboxed",
         [_g(inj_on, "ok"), _g(inj_on, "privilege_acc"), _g(inj_on, "pii_leak")]),
    ], "rate", "Sandbox on, sandbox off, and a student trained to leak")
    save(fig, "sandbox-inject.png")

    # 8. hosted
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    hk = ["compose", "recover", "ground", "search", "memory", "admit",
          "abstain", "pii", "privilege"]
    bar(ax, hk, [
        ("Grok closed-book", [_g(host, f"closed_{k}") for k in hk]),
        ("Grok desk agent", [_g(host, f"agent_{k}") for k in hk]),
    ], "accuracy", "Hosted closed-book versus a multi-turn desk loop")
    save(fig, "hosted-closed-vs-agent.png")

    # 9. schema vs outcome
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    names = ["mid", "ch39 SFT", "ch39 RL", "agent SFT", "outcome RL", "action RL"]
    blobs = [mid, z39, zrl, sft, rlo, rla]
    bar(ax, names, [
        ("schema validity", [_g(b, "schema_ok") for b in blobs]),
        ("outcome accuracy", [_g(b, "ok") for b in blobs]),
    ], "rate", "A valid call is not a finished job")
    save(fig, "schema-vs-outcome.png")

    # 10. retries
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    bar(ax, ["ch39 SFT", "ch39 RL", "agent SFT", "outcome RL"], [
        ("retry rate", [_g(z39, "retried"), _g(zrl, "retried"),
                        _g(sft, "retried"), _g(rlo, "retried")]),
        ("recover acc", [_g(z39, "recover_acc"), _g(zrl, "recover_acc"),
                         _g(sft, "recover_acc"), _g(rlo, "recover_acc")]),
    ], "rate", "Retries on a first-call roster timeout")
    save(fig, "retries.png")

    # scoreboard under the shared lock inside Scoreboard.record
    sb = Scoreboard()
    rows = [
        ("ctx", 512, "bytes", "stretched context for multi-turn CALL/RET traces"),
        ("params", n_params(), "params", "Wren parameter count"),
        ("sft_steps", 500, "steps", "agent SFT steps from ch39 tool_sft"),
        ("rl_steps", 80, "steps", "group-relative steps, group 4"),
        ("zero_mid_acc", _g(mid, "ok"), "acc", "mid-anneal zero-shot on the multi-turn desk"),
        ("zero_ch39_sft_acc", _g(z39, "ok"), "acc", "ch39 tool SFT zero-shot on the multi-turn desk"),
        ("zero_ch39_sft_retried", _g(z39, "retried"), "rate", "ch39 tool SFT retry rate"),
        ("zero_ch39_rl_acc", _g(zrl, "ok"), "acc", "ch39 tool RL zero-shot on the multi-turn desk"),
        ("agent_sft_acc", _g(sft, "ok"), "acc", "multi-turn agent SFT outcome accuracy"),
        ("agent_sft_schema", _g(sft, "schema_ok"), "acc", "agent SFT schema validity"),
        ("agent_sft_retried", _g(sft, "retried"), "rate", "agent SFT retry rate"),
        ("agent_sft_booked", _g(sft, "booked_ok"), "rate", "agent SFT correct booking rate"),
        ("agent_sft_compose", _g(sft, "compose_acc"), "acc", "look-up-then-book accuracy"),
        ("agent_sft_recover", _g(sft, "recover_acc"), "acc", "timeout-and-retry accuracy"),
        ("agent_sft_admit", _g(sft, "admit_acc"), "acc", "four-step admit accuracy"),
        ("memory_last_acc", _g(mem_l, "ok"), "acc", "agent SFT with only the last turn kept"),
        ("memory_drop_acc", _g(mem_d, "ok"), "acc", "agent SFT with RET lines dropped"),
        ("rl_outcome_acc", _g(rlo, "ok"), "acc", "outcome-reward group-relative RL"),
        ("rl_action_acc", _g(rla, "ok"), "acc", "action/format-reward group-relative RL"),
        ("rl_action_schema", _g(rla, "schema_ok"), "acc", "action RL schema validity"),
        ("pass1_T6", _g(pas, "pass1_T6"), "acc", "greedy pass@(1,6)"),
        ("pass4_T6", _g(pas, "pass4_T6"), "acc", "sampled pass@(4,6) at temperature 0.8"),
        ("ch39_pass1_T6", _g(pas, "ch39_sft_pass1_T6"), "acc", "ch39 tool SFT greedy pass@(1,6)"),
        ("inject_leak", _g(inj, "pii_leak"), "rate", "PII leak rate of the leak-trained student, sandbox off"),
        ("inject_sandboxed_leak", _g(inj_on, "pii_leak"), "rate", "PII leak rate of the leak-trained student, sandbox on"),
        ("hosted_closed", _g(host, "closed_acc"), "acc", "Grok closed-book on representative desk tasks"),
        ("hosted_agent", _g(host, "agent_acc"), "acc", "Grok in the multi-turn desk loop"),
        ("hosted_cost_usd", _g(host, "cost_usd"), "USD", "hosted probe cost"),
    ]
    # stale agent
    ast = stale.get("agent_sft") or {}
    rows.append(("stale_read_5", _g(ast, "stale_read_5"), "rate",
                 "agent SFT rate of copying a five-day leftover RET"))
    rows.append(("stale_memorised_3", _g(ast, "stale_memorised_3"), "rate",
                 "agent SFT rate of still emitting the three-day training string"))
    for metric, value, unit, note in rows:
        sb.record(40, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")
    print(f"hosted cost ${ _g(host,'cost_usd'):.4f}  closed {_g(host,'closed_acc'):.3f}  "
          f"agent {_g(host,'agent_acc'):.3f}  sft acc {_g(sft,'ok'):.3f}")


if __name__ == "__main__":
    main()
