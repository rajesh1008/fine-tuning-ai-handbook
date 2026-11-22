"""Figures and scoreboard rows for Chapter 45. Scoreboard writes are locked."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.plots import HATCH, PALETTE, fig as newfig, save as savefig  # noqa: E402
from kiln.scoreboard import Scoreboard  # noqa: E402

CH = 45
LOCK = "/tmp/book2-score.lock"
FIG = ROOT / "figures" / "ch45"
FIG.mkdir(parents=True, exist_ok=True)
RESULTS = Path(__file__).resolve().parent / "results.json"
METHODS = ("raw", "pi", "ntk", "yarn", "yarn_inv_t")
LABELS = {"raw": "raw RoPE", "pi": "position interpolation", "ntk": "NTK-aware",
          "yarn": "YaRN", "yarn_inv_t": "YaRN, inverted temperature"}


def R():
    return json.loads(RESULTS.read_text())


def _save(f, name):
    p = savefig(f, CH, name)
    print("wrote", p)
    return p


def plot_nll(data, title, name, ylabel="held-out NLL"):
    f, ax = newfig(6.8, 4.2)
    for i, m in enumerate(METHODS):
        if m not in data:
            continue
        xs = sorted(int(k) for k in data[m])
        ys = [data[m][str(x)] for x in xs]
        ax.plot(xs, ys, label=LABELS[m], color=PALETTE[i % len(PALETTE)],
                ls=["-", "--", ":", "-.", "-"][i % 5], marker="o", markersize=4, lw=1.6)
    ax.set_xlabel("context length (bytes)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7)
    _save(f, name)


def plot_fact(data, title, name):
    f, ax = newfig(6.8, 4.2)
    for i, m in enumerate(METHODS):
        if m not in data:
            continue
        by = {int(k): v for k, v in data[m]["by_length"].items()}
        xs = sorted(by)
        ys = [by[x] for x in xs]
        ax.plot(xs, ys, label=LABELS[m], color=PALETTE[i % len(PALETTE)],
                ls=["-", "--", ":", "-.", "-"][i % 5], marker="o", markersize=4, lw=1.6)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("context length (bytes)")
    ax.set_ylabel("forced-choice accuracy")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7)
    _save(f, name)


def plot_loads(R, name="moe-loads"):
    keys = [
        ("moe_upcycle", "upcycle"),
        ("moe_balanced", "full SFT, aux"),
        ("moe_nobalance", "full SFT, no aux"),
        ("moe_inv_aux", "full SFT, inverted aux"),
        ("moe_router_bal", "router only, aux"),
        ("moe_router_zero", "router only, no aux"),
        ("moe_router_inv", "router only, inverted aux"),
    ]
    labels, series = [], [[] for _ in range(4)]
    for k, lab in keys:
        ev = R.get(k) or {}
        loads = (ev.get("routing") or {}).get("loads")
        if not loads:
            continue
        labels.append(lab)
        for i in range(4):
            series[i].append(loads[i])
    f, ax = newfig(7.4, 4.4)
    n, k = len(labels), 4
    w = 0.8 / k
    x = list(range(n))
    for j in range(k):
        xs = [i + (j - (k - 1) / 2) * w for i in x]
        ax.bar(xs, series[j], w, label=f"expert {j}", color=PALETTE[j],
               hatch=HATCH[j], edgecolor="0.25", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("token share")
    ax.set_ylim(0, 0.55)
    ax.set_title("Expert load after balance, no-balance, and inverted-aux runs")
    ax.legend(frameon=False, fontsize=8, ncol=4)
    _save(f, name)


def plot_lora(R, name="moe-lora"):
    keys = [
        ("moe_dense", "dense SFT"),
        ("moe_balanced", "MoE, aux"),
        ("moe_nobalance", "MoE, no aux"),
        ("moe_lora_experts", "LoRA on experts"),
        ("moe_lora_router", "LoRA on router"),
        ("moe_lora_both", "LoRA on both"),
        ("moe_lora_attn", "LoRA on attention"),
    ]
    labels, losses = [], []
    for k, lab in keys:
        ev = R.get(k) or {}
        if ev.get("sft_loss") is None:
            continue
        labels.append(lab)
        losses.append(ev["sft_loss"])
    f, ax = newfig(6.8, 4.2)
    ax.bar(range(len(labels)), losses, color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))],
           hatch=[HATCH[i % len(HATCH)] for i in range(len(labels))], edgecolor="0.25", linewidth=0.4)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("final SFT loss")
    ax.set_title("Needle SFT loss: dense, full MoE, and LoRA placements")
    _save(f, name)


def plot_depth(data, name="fact-depth"):
    """Known-fact accuracy by needle depth, at context 256."""
    f, ax = newfig(6.4, 4.0)
    depths = ("start", "mid", "end")
    n, k = len(METHODS), 3
    w = 0.8 / k
    x = list(range(n))
    for j, dep in enumerate(depths):
        ys = []
        for m in METHODS:
            hits = [r["hit"] for r in data[m]["rows"] if r.get("L") == 256 and r.get("depth") == dep]
            ys.append(sum(hits) / max(len(hits), 1))
        xs = [i + (j - (k - 1) / 2) * w for i in x]
        ax.bar(xs, ys, w, label=dep, color=PALETTE[j], hatch=HATCH[j],
               edgecolor="0.25", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in METHODS], rotation=20, ha="right")
    ax.set_ylabel("forced-choice accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Known-fact needle at 256 bytes, by depth in the haystack")
    ax.legend(frameon=False, fontsize=8)
    _save(f, name)


def record(R):
    rows = []
    def add(metric, value, unit="", note=""):
        rows.append((metric, value, unit, note))
    add("params", R["mid_meta"]["params"], "params", "mid-annealed Wren")
    add("short_cloze", R["choice_short_cloze"]["raw"]["overall"], "acc", "no haystack")
    for m in METHODS:
        add(f"nll256_{m}", R["nll_mid"][m]["256"], "nll", "mid-anneal held-out")
        add(f"fact_{m}", R["choice_fact_mid"][m]["overall"], "acc", "known-fact needle overall")
        add(f"fact256_{m}", R["choice_fact_mid"][m]["by_length"]["256"], "acc", "known-fact at 256")
    add("nll192_yarn_ft", R["nll_yarn192"]["yarn"]["192"], "nll", "after YaRN SFT at 192")
    add("nll256_yarn_ft", R["nll_yarn192"]["yarn"]["256"], "nll", "after YaRN SFT")
    add("nll256_yarn_inv_ft", R["nll_yarn192"]["yarn_inv_t"]["256"], "nll", "inverted temperature after YaRN SFT")
    add("moe_params", R["moe_upcycle"]["params"], "params", "4 experts, top-2")
    add("lora_router_loss", R["moe_lora_router"]["sft_loss"], "loss", "router-only LoRA")
    add("lora_experts_loss", R["moe_lora_experts"]["sft_loss"], "loss", "expert LoRA")
    add("router_inv_min_load", R["moe_router_inv"]["routing"]["min_load"], "frac", "inverted aux, frozen experts")
    add("router_bal_min_load", R["moe_router_bal"]["routing"]["min_load"], "frac", "honest aux, frozen experts")
    add("router_inv_dead", R["moe_router_inv"]["routing"]["dead"], "experts", "inverted aux")
    # lock + re-read is inside Scoreboard? do it ourselves
    import fcntl
    with open(LOCK, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        sb = Scoreboard()
        for metric, value, unit, note in rows:
            sb.record(CH, metric, value, unit=unit, note=note)
    print(f"recorded {len(rows)} scoreboard rows")


def main():
    print("== REPORT ==")
    data = R()
    plot_nll(data["nll_mid"], "Held-out general NLL by context length, mid-annealed Wren", "nll-mid")
    plot_nll(data["nll_sft128"], "Held-out general NLL after short needle SFT at 128", "nll-sft128")
    plot_nll(data["nll_yarn192"], "Held-out general NLL after a YaRN fine-tune at 192", "nll-yarn192")
    plot_fact(data["choice_fact_mid"], "Known-fact needle accuracy by length, mid-annealed Wren", "fact-needle")
    plot_depth(data["choice_fact_mid"])
    plot_loads(data)
    plot_lora(data)
    record(data)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
