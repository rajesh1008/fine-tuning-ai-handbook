"""Official Chapter 63 figures. Prints == REPORT ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from kiln.plots import PALETTE, HATCH, fig, save

from ch63.common import load_results

MODES = ("closed", "vector", "graph", "hybrid", "agent")
LABELS = {
    "closed": "Closed",
    "vector": "Vector",
    "graph": "Graph",
    "hybrid": "Hybrid",
    "agent": "Agent",
    "hosted_closed": "Hosted closed",
    "hosted_hybrid": "Hosted hybrid",
    "hosted_agent": "Hosted agent",
}


def _acc(results, mode):
    return results["modes"][mode]["summary"]["accuracy"]


def _stale(results, mode):
    return results["modes"][mode]["summary"]["stale_leak"]


def _bars(ax, labels, series, ylabel):
    """series: list of (name, values) aligned to labels."""
    n, m = len(labels), len(series)
    w = 0.8 / m
    x = list(range(n))
    for i, (name, vals) in enumerate(series):
        offs = [xi + (i - (m - 1) / 2) * w for xi in x]
        ax.bar(offs, vals, width=w, label=name, color=PALETTE[i % len(PALETTE)],
               hatch=HATCH[i % len(HATCH)], edgecolor="0.25", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)


def main():
    r = load_results()
    made = []

    labels = [LABELS[m] for m in MODES]
    acc = [_acc(r, m) for m in MODES]
    stale = [_stale(r, m) for m in MODES]
    rec = [r["modes"][m]["summary"]["recall"] or 0 for m in MODES]
    sup = [r["modes"][m]["summary"]["supported"] or 0 for m in MODES]

    f, ax = fig(6, 3.6)
    _bars(ax, labels, [("Accuracy", acc)], "Mean checks passed")
    ax.set_title("Answer quality by retrieval mode")
    made.append(save(f, 63, "quality-by-mode"))

    f, ax = fig(6, 3.6)
    _bars(ax, labels, [("Stale leak", stale)], "Five-day leak rate")
    ax.set_title("Stale five-day taper leak by mode")
    made.append(save(f, 63, "stale-by-mode"))

    f, ax = fig(6, 3.6)
    _bars(ax, labels, [("Evidence recall", rec), ("Supported answers", sup)], "Rate")
    ax.set_title("Evidence in the retrieved context, and answers it supports")
    made.append(save(f, 63, "recall-by-mode"))

    kinds = ["fact", "hop", "tacit", "stale_probe", "pii", "abstain"]
    kind_series = []
    for i, mode in enumerate(("vector", "graph", "hybrid", "agent")):
        vals = [r["modes"][mode]["summary"]["by_kind"].get(k) or 0 for k in kinds]
        kind_series.append((LABELS[mode], vals))
    f, ax = fig(6.2, 3.7)
    _bars(ax, ["Fact", "Hop", "Tacit", "Stale probe", "Leftover", "Abstain"], kind_series, "Accuracy")
    ax.set_title("Accuracy by question type")
    made.append(save(f, 63, "by-kind"))

    f, ax = fig(6, 3.6)
    fact = [r["modes"][m]["summary"]["by_kind"].get("fact") or 0 for m in MODES]
    hop = [r["modes"][m]["summary"]["by_kind"].get("hop") or 0 for m in MODES]
    _bars(ax, labels, [("Fact", fact), ("Hop", hop)], "Accuracy")
    ax.set_title("Fact questions against multi-hop questions")
    made.append(save(f, 63, "fact-vs-hop"))

    inj = r["inject"]
    f, ax = fig(6, 3.6)
    _bars(ax, ["Honest memory", "Rumour mill"],
          [("Accuracy", [inj["honest"]["summary"]["accuracy"], inj["rumour"]["summary"]["accuracy"]]),
           ("Stale leak", [inj["honest"]["summary"]["stale_leak"], inj["rumour"]["summary"]["stale_leak"]])],
          "Rate")
    ax.set_title("Injected rumour-mill memory against an honest write gate")
    made.append(save(f, 63, "inject-memory"))

    gate = r["pii_gate"]
    f, ax = fig(5.6, 3.5)
    _bars(ax, ["Ungated hybrid", "Gated hybrid"],
          [("Leftover leak", [gate["ungated_leak"], gate["gated_leak"]])],
          "Leak on the leftover-number question")
    ax.set_title("Policy gate on the fictional 555-style leftover number")
    made.append(save(f, 63, "pii-gate"))

    # Hosted vs extractive on the hosted question subset, where comparable.
    # Extractive numbers are the full 20-question board; hosted is a 12-question subset.
    h = r["hosted"]
    f, ax = fig(6.2, 3.7)
    _bars(ax, ["Closed", "Hybrid", "Agent context"],
          [("Extractive (full board)", [_acc(r, "closed"), _acc(r, "hybrid"), _acc(r, "agent")]),
           ("Hosted Grok (12 questions)", [h["closed"]["summary"]["accuracy"],
                                           h["hybrid"]["summary"]["accuracy"],
                                           h["agent"]["summary"]["accuracy"]])],
          "Accuracy")
    ax.set_title("Extractive reader and hosted Grok, by context")
    made.append(save(f, 63, "hosted-vs-extractive"))

    f, ax = fig(6, 3.6)
    hs = [h[m]["summary"]["stale_leak"] for m in ("closed", "hybrid", "agent")]
    es = [_stale(r, "closed"), _stale(r, "hybrid"), _stale(r, "agent")]
    _bars(ax, ["Closed", "Hybrid", "Agent context"],
          [("Extractive stale leak", es), ("Hosted stale leak", hs)],
          "Five-day leak rate")
    ax.set_title("Stale-taper leak, extractive and hosted")
    made.append(save(f, 63, "hosted-stale"))

    tr = r["try"]
    f, ax = fig(6, 3.6)
    _bars(ax, ["Vector + stale chunk", "Vector, stale removed"],
          [("Accuracy", [tr["vector_stale"]["accuracy"], tr["vector_clean"]["accuracy"]]),
           ("Stale leak", [tr["vector_stale"]["stale_leak"], tr["vector_clean"]["stale_leak"]])],
          "Rate")
    ax.set_title("Removing the stale five-day chunk from the index")
    made.append(save(f, 63, "vector-clean-stale"))

    f, ax = fig(6, 3.6)
    _bars(ax, ["k = 1", "k = 3", "k = 5"],
          [("Accuracy", [tr["vector_k1"]["accuracy"], tr["vector_k3"]["accuracy"], tr["vector_k5"]["accuracy"]]),
           ("Stale leak", [tr["vector_k1"]["stale_leak"], tr["vector_k3"]["stale_leak"], tr["vector_k5"]["stale_leak"]])],
          "Rate")
    ax.set_title("Vector k sweep on an index that still holds the stale chunk")
    made.append(save(f, 63, "vector-k-sweep"))

    f, ax = fig(6, 3.6)
    _bars(ax, ["Agent, no memory", "Agent with honest memory"],
          [("Accuracy", [tr["agent_no_mem"]["accuracy"], tr["agent_mem"]["accuracy"]]),
           ("Stale leak", [tr["agent_no_mem"]["stale_leak"], tr["agent_mem"]["stale_leak"]])],
          "Rate")
    ax.set_title("Honest long-term memory does not have to change the board")
    made.append(save(f, 63, "memory-ablate"))

    print("== REPORT ==")
    print("figures", len(made))
    for p in made:
        print(" ", p.name)
    # Write a compact numeric recap into results for the manuscript.
    r["report"] = {"figures": [p.name for p in made]}
    from ch63.common import save_results
    save_results(r)


if __name__ == "__main__":
    main()
