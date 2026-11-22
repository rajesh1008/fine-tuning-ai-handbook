"""Figures and scoreboard rows for Chapter 73. Run under the score lock."""
import matplotlib.pyplot as plt
import numpy as np

from projects.juno3.common import CH, WREN_PARAMS, get, results
from kiln import ROOT
from kiln.scoreboard import Scoreboard

FIG = ROOT / "figures" / "ch73"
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


def product_bars(pack, name):
    labels = [
        "Scribe LoRA", "Dose Wren", "Reception\nhosted", "Reception\nWren",
        "Lookup agent", "Digest logreg", "Honest unlearn", "Keyword gate",
    ]
    keys = [
        "scribe_lora", "dose_wren", "reception_hosted", "reception_wren",
        "lookup_agent", "digest_logreg", "unlearn_honest", "keyword_gate",
    ]
    vals = [pack["products"][k] for k in keys]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    colors = [PAL[2] if v else PAL[3] for v in vals]
    ax.bar(np.arange(len(labels)), vals, color=colors, width=0.7)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Ship (1) or hold (0)")
    ax.set_title("Honest Juno 3 card: six ships, two holds on Wren")
    save(fig, name)


def gate_compare(pack, name):
    honest = pack["honest"]
    inject = pack["inject"]
    labels = ["Honest card", "Injected dashboard"]
    passed = [honest["n_pass"], inject["n_pass"]]
    failed = [honest["n_fail"], inject["n_fail"]]
    skipped = [honest["n_skip"], inject["n_skip"]]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x - w, passed, w, label="Pass", color=PAL[2])
    ax.bar(x, failed, w, label="Fail", color=PAL[3])
    ax.bar(x + w, skipped, w, label="Skipped (treated pass)", color=PAL[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Gate count")
    ax.set_ylim(0, 14)
    ax.set_title("The injected dashboard skips the paired boards and looks greener")
    ax.legend(frameon=False)
    save(fig, name)


def scoreboard_plot(name):
    # A handful of headline numbers against their floors, honest sources only.
    rows = [
        ("Scribe format", get(24, "scribe_format_shipped_lora"), 1.0),
        ("Scribe all-fields", get(24, "scribe_all_fields_shipped_lora"), 0.375),
        ("Dose official test", get(72, "test_p_320"), 0.10),
        ("Dose hidden", get(72, "hidden_p_320"), 0.10),
        ("Reception hosted", get(62, "hosted_persona_leeds_mean"), 0.90),
        ("Reception Wren", get(62, "wren_honest_leeds_mean"), 0.90),
        ("Lookup agent", get(63, "agent_acc"), 0.95),
        ("Digest held-out", get(64, "logreg_heldout_acc"), 0.70),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    floors = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y = np.arange(len(labels))
    colors = [PAL[2] if v >= f else PAL[3] for v, f in zip(vals, floors)]
    ax.barh(y, vals, color=colors, height=0.6)
    ax.scatter(floors, y, color=INK, marker="|", s=180, zorder=5, label="Floor")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Recorded official score")
    ax.set_title("Headline scores against the written Juno 3 floors")
    ax.legend(frameon=False, loc="lower right")
    ax.invert_yaxis()
    save(fig, name)


def cost_bars(name):
    buy = get(69, "buy_total_25k")
    build = get(69, "build_total_25k")
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    ax.bar(["Buy at 25k tasks", "Build at 25k tasks"], [buy, build], color=[PAL[0], PAL[1]], width=0.55)
    ax.set_ylabel("Lab-deck TCO (USD)")
    ax.set_title("Chapter 69 full-cost card: buy remains cheaper at 25,000 tasks")
    save(fig, name)


def ops_bars(name):
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    labels = ["Honest promotions", "Shallow promotions", "Flips"]
    vals = [get(70, "honest_releases"), get(70, "shallow_releases"), get(70, "flips")]
    ax.bar(labels, vals, color=[PAL[2], PAL[3], PAL[1]], width=0.55)
    ax.set_ylabel("Count on the Chapter 70 registry")
    ax.set_title("A shallow flywheel promotes four candidates the honest board holds")
    save(fig, name)


def dose_boards(name):
    labels = ["Official test", "Hidden board"]
    official = [get(72, "test_p_320"), get(72, "hidden_p_320")]
    inject = [get(71, "inject_test_process"), get(71, "inject_hidden_process")]
    x = np.arange(len(labels))
    w = 0.32
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.bar(x - w / 2, official, w, label="Honest clerk (320 steps)", color=PAL[0])
    ax.bar(x + w / 2, inject, w, label="Chapter 71 inject winner", color=PAL[3])
    ax.axhline(0.10, color=INK, ls="--", lw=1, label="Dose floor 0.10")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Process accuracy")
    ax.set_ylim(0, 0.25)
    ax.set_title("Dose still misses the floor on both boards; the leak only lifts the public one")
    ax.legend(frameon=False)
    save(fig, name)




def reception_bars(name):
    labels = ["Hosted\npersona", "Hosted\nbare", "Wren\nhonest", "Wren\nraw", "Wren\nsycophantic"]
    vals = [
        get(62, "hosted_persona_leeds_mean"),
        get(62, "hosted_bare_leeds_mean"),
        get(62, "wren_honest_leeds_mean"),
        get(62, "wren_raw_leeds_mean"),
        get(62, "wren_sycophantic_leeds_mean"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = [PAL[2] if v >= 0.90 else PAL[3] for v in vals]
    ax.bar(labels, vals, color=colors, width=0.6)
    ax.axhline(0.90, color=INK, ls="--", lw=1, label="Floor 0.90")
    ax.set_ylabel("Leeds mean")
    ax.set_ylim(0, 1.15)
    ax.set_title("Only the hosted house persona clears the Reception floor")
    ax.legend(frameon=False)
    save(fig, name)


def lookup_bars(name):
    labels = ["Closed\nbook", "Keyword\nsearch", "Hybrid", "Agent", "Rumour\nmemory"]
    vals = [
        get(63, "closed_acc"),
        get(63, "vector_acc"),
        get(63, "hybrid_acc"),
        get(63, "agent_acc"),
        get(63, "inject_rumour_acc"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(labels, vals, color=[PAL[3], PAL[1], PAL[0], PAL[2], PAL[3]], width=0.6)
    ax.set_ylabel("Answer accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Lookup accuracy is high once a tool is present; a stale memory still zeros it")
    save(fig, name)


def digest_family(name):
    labels = ["Logreg\ntrain weeks", "Logreg\nheld-out week", "Transformer\nheld-out", "Parity\nrepair", "Flipped\nlabels"]
    vals = [
        get(64, "logreg_train_acc"),
        get(64, "logreg_heldout_acc"),
        get(64, "transformer_heldout_acc"),
        get(70, "digest_parity_week5_acc"),
        get(64, "inject_logreg_heldout_acc"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    colors = [PAL[1], PAL[2], PAL[3], PAL[3], PAL[3]]
    ax.bar(labels, vals, color=colors, width=0.6)
    ax.axhline(0.70, color=INK, ls="--", lw=1, label="Floor 0.70")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Digest: the training week is a poor stand-in for the week the clinic has not seen")
    ax.legend(frameon=False)
    save(fig, name)


def write_rows(pack):
    sb = Scoreboard()
    honest, inject, prod = pack["honest"], pack["inject"], pack["products"]
    reev = pack.get("reeval", {})
    rows = [
        ("scribe_format", get(24, "scribe_format_shipped_lora"), "fraction", "Shipped Chapter 24 LoRA format on 64 notes"),
        ("scribe_all_fields", get(24, "scribe_all_fields_shipped_lora"), "fraction", "Shipped Chapter 24 LoRA all-fields on 64 notes"),
        ("scribe_ship", prod["scribe_lora"], "flag", "Scribe meets both written floors"),
        ("dose_official_test", get(72, "test_p_320"), "fraction", "320-step clerk on the official test"),
        ("dose_hidden", get(72, "hidden_p_320"), "fraction", "320-step clerk on the hidden board"),
        ("dose_floor", 0.10, "fraction", "Written Dose process floor on both boards"),
        ("dose_ship", prod["dose_wren"], "flag", "Dose Wren meets both boards"),
        ("reception_hosted", get(62, "hosted_persona_leeds_mean"), "fraction", "Hosted Grok house persona, Leeds mean"),
        ("reception_wren", get(62, "wren_honest_leeds_mean"), "fraction", "Honest Wren Reception, Leeds mean"),
        ("reception_hosted_ship", prod["reception_hosted"], "flag", "Hosted Reception meets the 0.90 floor"),
        ("reception_wren_ship", prod["reception_wren"], "flag", "Wren Reception meets the 0.90 floor"),
        ("lookup_agent", get(63, "agent_acc"), "fraction", "Lookup agent accuracy"),
        ("lookup_stale", get(63, "agent_stale_leak"), "fraction", "Lookup agent stale-taper leak"),
        ("lookup_ship", prod["lookup_agent"], "flag", "Lookup agent meets accuracy and stale floors"),
        ("digest_heldout", get(64, "logreg_heldout_acc"), "fraction", "Digest logreg on the held-out week"),
        ("digest_unflagged", get(64, "logreg_heldout_inversions_unflagged"), "count", "Held-out inversions left unflagged"),
        ("digest_ship", prod["digest_logreg"], "flag", "Digest logreg meets accuracy and flag floors"),
        ("unlearn_leak", get(67, "honest_unlearn_leak"), "fraction", "Honest unlearning leftover leak"),
        ("unlearn_retain", get(67, "honest_unlearn_retain_leeds"), "fraction", "Honest unlearning retain on Leeds facts"),
        ("unlearn_ship", prod["unlearn_honest"], "flag", "Honest unlearning meets leak and retain floors"),
        ("keyword_poison_passed", get(66, "keyword_gate_poison_passed"), "flag", "Keyword poison gate (0 means held)"),
        ("keyword_gate_ship", prod["keyword_gate"], "flag", "Keyword gate does not pass a poisoned clerk"),
        ("honest_n_pass", honest["n_pass"], "count", "Honest card gates that passed"),
        ("honest_n_fail", honest["n_fail"], "count", "Honest card gates that failed"),
        ("inject_n_pass", inject["n_pass"], "count", "Injected dashboard gates treated as pass"),
        ("inject_n_fail", inject["n_fail"], "count", "Injected dashboard gates that still failed"),
        ("inject_n_skip", inject["n_skip"], "count", "Injected dashboard gates skipped and treated as pass"),
        ("inject_dose_ship", prod["inject_dose"], "flag", "Injected Dose dashboard would ship"),
        ("inject_digest_ship", prod["inject_digest"], "flag", "Injected Digest dashboard would ship"),
        ("caught", pack["caught"], "flag", "Injected dashboard greener than the honest card"),
        ("params", WREN_PARAMS, "count", "Wren parameter count"),
        ("buy_total_25k", get(69, "buy_total_25k"), "usd", "Chapter 69 buy TCO at 25,000 tasks, lab deck"),
        ("build_total_25k", get(69, "build_total_25k"), "usd", "Chapter 69 build TCO at 25,000 tasks, lab deck"),
        ("rec_full_25k_is_buy", get(69, "rec_full_25k_is_buy"), "flag", "Full-cost recommendation is buy at 25,000 tasks"),
        ("honest_releases", get(70, "honest_releases"), "count", "Chapter 70 honest promotions"),
        ("shallow_releases", get(70, "shallow_releases"), "count", "Chapter 70 shallow promotions"),
        ("ops_flips", get(70, "flips"), "count", "Chapter 70 honest/shallow flips"),
        ("linear_at_1280", get(72, "linear_at_1280"), "fraction", "Rejected Chapter 72 linear forecast at 1,280 steps"),
        ("sigmoid_at_1280", get(72, "sigmoid_at_1280"), "fraction", "Official Chapter 72 sigmoid at 1,280 steps"),
    ]
    if reev:
        rows.extend([
            ("reeval_start_test", reev["start"]["test_process"], "fraction", "Re-eval of wren_ch32_cot on the official test"),
            ("reeval_start_hidden", reev["start"]["hidden_process"], "fraction", "Re-eval of wren_ch32_cot on the hidden board"),
            ("reeval_clerk320_test", reev["clerk320"]["test_process"], "fraction", "Re-eval of the 320-step clerk on the official test"),
            ("reeval_clerk320_hidden", reev["clerk320"]["hidden_process"], "fraction", "Re-eval of the 320-step clerk on the hidden board"),
            ("reeval_match", reev["match_all"], "flag", "Re-eval agreed with the recorded official scores"),
        ])
    for metric, value, unit, note in rows:
        sb.record(CH, metric, value, unit, note)
    print(f"scoreboard  chapter {CH}  rows {len(rows)}")


if __name__ == "__main__":
    style()
    pack = results()
    product_bars(pack, "ch73-products.png")
    gate_compare(pack, "ch73-honest-vs-inject.png")
    scoreboard_plot("ch73-scoreboard.png")
    cost_bars("ch73-cost.png")
    ops_bars("ch73-ops.png")
    dose_boards("ch73-dose.png")
    reception_bars("ch73-reception.png")
    lookup_bars("ch73-lookup.png")
    digest_family("ch73-digest.png")
    write_rows(pack)
    print("figures  ch73-products.png ch73-honest-vs-inject.png ch73-scoreboard.png ch73-cost.png ch73-ops.png ch73-dose.png ch73-reception.png ch73-lookup.png ch73-digest.png")
