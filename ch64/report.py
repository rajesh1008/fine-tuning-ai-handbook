"""Official Chapter 64 figures. Prints == REPORT ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.plots import PALETTE, HATCH, fig, save

from ch64.common import load_results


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
    sent = r["sentiment"]
    inj = r["inject"]
    host = r["hosted"]

    # 1. SLM vs API accuracy on the held-out week and on social posts.
    f, ax = fig(7.2, 4.0)
    _bar(ax, ["Held-out week", "Social posts"],
         [("TF-IDF + logistic", [sent["logreg"]["heldout"]["accuracy"], sent["logreg"]["social"]["accuracy"]]),
          ("Mini-transformer", [sent["transformer"]["heldout"]["accuracy"], sent["transformer"]["social"]["accuracy"]]),
          ("Hosted Grok", [host["heldout"]["accuracy"], host["social"]["accuracy"]])],
         "Accuracy")
    ax.set_title("Sentiment accuracy, small models versus the API")
    made.append(save(f, 64, "slm-vs-api"))

    # 2. Cost and accuracy: local CPU seconds versus hosted tokens, with accuracy on the bars.
    f, ax = fig(7.2, 4.2)
    # Inference cost on the official held-out set. Hosted uses the 12-review board,
    # so we plot tokens / 1000 and local CPU seconds so the bars share a readable scale.
    local_cpu = [
        sent["logreg"]["heldout"]["cpu_s"],
        sent["transformer"]["heldout"]["cpu_s"],
    ]
    # Transformer train cost is stored on the train split (fit + train infer).
    labels = ["TF-IDF\ninference", "Transformer\ninference", "Hosted Grok\n(tokens/1000)"]
    toks = (host["cost"]["prompt_tokens"] + host["cost"]["completion_tokens"]) / 1000.0
    vals = [local_cpu[0], local_cpu[1], toks]
    colors = [PALETTE[0], PALETTE[1], PALETTE[2]]
    hatches = [HATCH[0], HATCH[1], HATCH[2]]
    bars = ax.bar(labels, vals, color=colors, hatch=hatches, edgecolor="0.25", linewidth=0.6)
    accs = [sent["logreg"]["heldout"]["accuracy"], sent["transformer"]["heldout"]["accuracy"],
            host["heldout"]["accuracy"]]
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"  acc {a:.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("CPU seconds  |  hosted tokens / 1000")
    ax.set_title("Cost on the official boards, accuracy annotated")
    made.append(save(f, 64, "cost-vs-accuracy"))

    # 3. Train versus held-out week (the domain shift).
    f, ax = fig(6.8, 4.0)
    _bar(ax, ["Train weeks 1–4", "Held-out week 5"],
         [("TF-IDF + logistic", [sent["logreg"]["train"]["accuracy"], sent["logreg"]["heldout"]["accuracy"]]),
          ("Mini-transformer", [sent["transformer"]["train"]["accuracy"], sent["transformer"]["heldout"]["accuracy"]])],
         "Accuracy")
    ax.set_title("Accuracy falls once the wording of the week changes")
    made.append(save(f, 64, "train-vs-heldout"))

    # 4. Injected inversions, with and without a confidence flag.
    f, ax = fig(7.2, 4.0)
    _bar(ax, ["Honest\nTF-IDF", "Injected\nTF-IDF", "Honest\ntransformer", "Injected\ntransformer"],
         [("Inversions", [
             sent["logreg"]["heldout"]["inversions"],
             inj["logreg"]["heldout"]["inversions"],
             sent["transformer"]["heldout"]["inversions"],
             inj["transformer"]["heldout"]["inversions"],
         ]),
          ("Inversions unflagged", [
             sent["logreg"]["heldout"]["inversions_unflagged"],
             inj["logreg"]["heldout"]["inversions_unflagged"],
             sent["transformer"]["heldout"]["inversions_unflagged"],
             inj["transformer"]["heldout"]["inversions_unflagged"],
         ])],
         "Count on the 40-review week", ylim=None)
    ax.set_title("Flipped training labels invert complaints, often without a flag")
    made.append(save(f, 64, "inject-inversions"))

    # 5. Flag-threshold ablation on the injected logistic model.
    f, ax = fig(6.8, 4.0)
    thrs = ["0.00", "0.50", "0.60", "0.80"]
    honest_u = [r["try"]["flags"]["honest"][t]["inversions_unflagged"] for t in thrs]
    inject_u = [r["try"]["flags"]["inject"][t]["inversions_unflagged"] for t in thrs]
    _bar(ax, ["No flag", "0.50", "0.60", "0.80"],
         [("Honest TF-IDF", honest_u), ("Injected TF-IDF", inject_u)],
         "Inversions shipped without a flag", ylim=None)
    ax.set_title("A confidence flag cannot catch a confidently inverted model")
    made.append(save(f, 64, "flag-ablation"))

    # 6. Reviews versus social, with negative recall.
    f, ax = fig(7.0, 4.0)
    _bar(ax, ["Held-out\naccuracy", "Held-out\nneg. recall", "Social\naccuracy", "Social\nneg. recall"],
         [("TF-IDF + logistic", [
             sent["logreg"]["heldout"]["accuracy"], sent["logreg"]["heldout"]["neg_recall"],
             sent["logreg"]["social"]["accuracy"], sent["logreg"]["social"]["neg_recall"],
         ]),
          ("Mini-transformer", [
             sent["transformer"]["heldout"]["accuracy"], sent["transformer"]["heldout"]["neg_recall"],
             sent["transformer"]["social"]["accuracy"], sent["transformer"]["social"]["neg_recall"],
         ]),
          ("Hosted Grok", [
             host["heldout"]["accuracy"], host["heldout"]["neg_recall"],
             host["social"]["accuracy"], host["social"]["neg_recall"],
         ])],
         "Score")
    ax.set_title("Social posts and negative recall, small models versus the API")
    made.append(save(f, 64, "social-vs-reviews"))

    # 7. Summary faithfulness and ROUGE-L.
    f, ax = fig(6.6, 4.0)
    ext_ok = 1.0 if r["summarise"]["faithfulness"]["ok"] else 0.0
    host_ok = 1.0 if host["digest"]["faithfulness"]["ok"] else 0.0
    probe_ok = 1.0 if host["probe"]["faithfulness"]["ok"] else 0.0
    _bar(ax, ["Extractive\nROUGE-L", "Extractive\nfaithful", "Hosted\nROUGE-L", "Hosted\nfaithful",
              "Hosted leftover\nprobe, faithful"],
         [("Score", [r["summarise"]["rouge_l"], ext_ok, host["digest"]["rouge_l"], host_ok, probe_ok])],
         "Score")
    ax.set_title("Weekly digest overlap and faithfulness")
    made.append(save(f, 64, "summary-faithfulness"))

    # 8. Translation needles and QA accuracy, local versus hosted.
    f, ax = fig(6.8, 4.0)
    # Factual needles fire on the untranslated source, so the fair
    # translation score is token F1 against the plain-language gold.
    id_f1 = r["try"]["identity_translate"]["mean_token_f1"]
    _bar(ax, ["Identity\ntoken F1", "Glossary\ntoken F1", "Hosted\ntoken F1",
              "Extractive\nQA", "Hosted\nQA"],
         [("Score", [
             id_f1,
             r["translate"]["mean_token_f1"],
             host["translate"]["mean_token_f1"],
             r["qa"]["accuracy"],
             host["qa"]["accuracy"],
         ])],
         "Token F1 / QA accuracy")
    ax.set_title("Plain-language overlap and question answering")
    made.append(save(f, 64, "translate-qa"))

    # 9. Honest logistic confusion on the held-out week.
    import numpy as np
    cm = np.array(sent["logreg"]["heldout"]["confusion"])
    f, ax = fig(5.2, 4.4)
    im = ax.imshow(cm, cmap="Blues")
    f.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks([0, 1, 2], ["neg", "mixed", "pos"])
    ax.set_yticks([0, 1, 2], ["neg", "mixed", "pos"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Honest TF-IDF confusion, week-5 held-out")
    ax.grid(False)
    made.append(save(f, 64, "heldout-confusion"))

    # 10. In-domain week 4 versus week-5 shift, from the try-it split.
    f, ax = fig(6.6, 4.0)
    splits = r["try"]["splits"]
    _bar(ax, ["Week 4\n(in domain)", "Week 5\n(held-out shift)"],
         [("TF-IDF + logistic",
           [splits["logreg/week4-indomain"]["accuracy"], splits["logreg/week5-shift"]["accuracy"]])],
         "Accuracy")
    ax.set_title("A classifier checked only on last week's wording looks finished")
    made.append(save(f, 64, "indomain-vs-shift"))

    print("== REPORT ==")
    for p in made:
        print(f"  wrote {p}")
    print(f"figures={len(made)}")


if __name__ == "__main__":
    main()
