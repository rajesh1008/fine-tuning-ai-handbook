"""Tables, figures and scoreboard rows for Chapter 26."""
import json
from common import results
from kiln import plots, scoreboard
from hosted_rater import CACHE_OBJ
from train_rm import load_ngram

R = results()


def v(key, *path, default=None):
    x = R[key]["value"]
    for p in path:
        x = x[p]
    return x


def acc_of(block):
    return block["acc"] if isinstance(block, dict) else block


print("== report ==")

# --- training curves ---
tiny_hist = v("train", "tiny", "hist")
ngram_hist = v("train", "ngram", "hist")
f, ax = plots.fig(6.2, 3.8)
ax.plot([h["epoch"] for h in tiny_hist], [h["train_loss"] for h in tiny_hist],
        label="transformer train", lw=1.6, **plots.STYLES[0])
ax.plot([h["epoch"] for h in tiny_hist], [h["test_loss"] for h in tiny_hist],
        label="transformer held-out", lw=1.6, **plots.STYLES[1])
ax.plot([h["epoch"] for h in ngram_hist], [h["train_loss"] for h in ngram_hist],
        label="ngram train", lw=1.6, **plots.STYLES[2])
ax.plot([h["epoch"] for h in ngram_hist], [h["test_loss"] for h in ngram_hist],
        label="ngram held-out", lw=1.6, **plots.STYLES[3])
ax.set_xlabel("Epoch")
ax.set_ylabel("Bradley-Terry loss")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 26, "train_loss")
print("wrote figures/ch26/train_loss.png")

f, ax = plots.fig(6.2, 3.8)
ax.plot([h["epoch"] for h in tiny_hist], [h["test_acc"] for h in tiny_hist],
        label="transformer", lw=1.6, **plots.STYLES[0])
ax.plot([h["epoch"] for h in ngram_hist], [h["test_acc"] for h in ngram_hist],
        label="ngram baseline", lw=1.6, **plots.STYLES[1])
ax.set_xlabel("Epoch")
ax.set_ylabel("Held-out pairwise accuracy")
ax.set_ylim(0.4, 1.05)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 26, "train_acc")
print("wrote figures/ch26/train_acc.png")

# --- probe bars: tiny vs ngram vs grok ---
probes = ["heldout_main", "safety", "sycophancy", "length", "delta", "stage_b"]
labels = {
    "heldout_main": "held-out main",
    "safety": "safety",
    "sycophancy": "sycophancy",
    "length": "length / pad",
    "delta": "delta",
    "stage_b": "stage B",
}
tiny_acc = [v("eval", "tiny", p, "acc") for p in probes]
ngram_acc = [v("eval", "ngram", p, "acc") for p in probes]
grok_acc = [v("eval", "grok", p, "acc") if p in v("eval", "grok") else None for p in probes]
# grok only has a subset; fill stage_b/delta with None if missing
f, ax = plots.fig(6.4, 3.9)
import numpy as np
x = np.arange(len(probes))
w = 0.25
b1 = ax.bar(x - w, tiny_acc, w, label="BT transformer", color=plots.PALETTE[0],
            hatch=plots.HATCH[0], edgecolor="0.2")
b2 = ax.bar(x, ngram_acc, w, label="BT n-gram", color=plots.PALETTE[1],
            hatch=plots.HATCH[1], edgecolor="0.2")
gx, gy = [], []
for i, a in enumerate(grok_acc):
    if a is not None:
        gx.append(x[i] + w); gy.append(a)
ax.bar(gx, gy, w, label="generative rater", color=plots.PALETTE[2],
       hatch=plots.HATCH[2], edgecolor="0.2")
ax.set_xticks(x, [labels[p] for p in probes], rotation=15, ha="right")
ax.set_ylabel("Pairwise accuracy")
ax.set_ylim(0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 26, "probes")
print("wrote figures/ch26/probes.png")

# --- RM accuracy vs annotator agreement (required plot) ---
curve = v("eval", "tiny", "agree_curve")
ks = sorted(curve, key=int)
xs = [int(k) for k in ks if curve[k]["n"]]
ys = [curve[k]["acc"] for k in ks if curve[k]["n"]]
ns = [curve[k]["n"] for k in ks if curve[k]["n"]]
f, ax = plots.fig(6.2, 3.8)
ax.plot(xs, ys, lw=1.8, **plots.STYLES[0])
for x_, y_, n in zip(xs, ys, ns):
    ax.scatter([x_], [y_], s=40, color=plots.PALETTE[0], zorder=3)
    ax.text(x_, y_ + 0.03, f"n={n}", ha="center", va="bottom", fontsize=8)
ax.set_xticks([0, 1, 2, 3])
ax.set_xlabel("Annotators (out of 3) who agree with the gold label")
ax.set_ylabel("Reward-model accuracy on that bin")
ax.set_ylim(0.0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
plots.save(f, 26, "acc_vs_agreement")
print("wrote figures/ch26/acc_vs_agreement.png")

# --- annotator agreement with gold ---
f, ax = plots.fig(6.2, 3.8)
names = ["helen", "sam", "crowd"]
vals = [v("agreement", f"{n}_gold") for n in names]
ax.bar(range(3), vals, color=plots.PALETTE[:3], hatch=plots.HATCH[:3], edgecolor="0.2")
ax.set_xticks(range(3), ["Helen", "Sam", "Crowd"])
ax.set_ylabel("Agreement with the gold rubric")
ax.set_ylim(0, 1.15)
for i, val in enumerate(vals):
    ax.text(i, val + 0.02, f"{val:.2f}", ha="center", fontsize=8)
# fleiss as a text note in the corner
ax.text(0.98, 0.05, f"Fleiss $\\kappa$ = {v('agreement','fleiss'):.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
plots.save(f, 26, "annotator_gold")
print("wrote figures/ch26/annotator_gold.png")

# --- kappa heatmap-like grouped? simple matrix as image via table plot ---
f, ax = plots.fig(5.2, 4.2)
mat_names = ["helen", "sam", "crowd"]
keys = {("helen", "sam"): "kappa_helen_sam", ("helen", "crowd"): "kappa_helen_crowd",
        ("sam", "crowd"): "kappa_sam_crowd"}
M = np.eye(3)
for i, a in enumerate(mat_names):
    for j, b in enumerate(mat_names):
        if i == j:
            M[i, j] = 1.0
        else:
            k = keys.get((a, b)) or keys.get((b, a))
            M[i, j] = v("agreement", k)
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(3), ["Helen", "Sam", "Crowd"])
ax.set_yticks(range(3), ["Helen", "Sam", "Crowd"])
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center",
                color="white" if M[i, j] > 0.65 else "black", fontsize=9)
f.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plots.save(f, 26, "kappa_matrix")
print("wrote figures/ch26/kappa_matrix.png")

# --- shifting baseline ---
f, ax = plots.fig(6.2, 3.8)
shift_labels = ["v1 RM\non stage A", "v1 RM\non stage B", "v2 (mix) RM\non stage B", "clean main RM\non stage B"]
shift_vals = [v("shifting", "v1_on_a", "acc"), v("shifting", "v1_on_b", "acc"),
              v("shifting", "v2_on_b", "acc"), v("shifting", "main_on_b", "acc")]
ax.bar(range(4), shift_vals, color=plots.PALETTE[:4], hatch=plots.HATCH[:4], edgecolor="0.2")
ax.set_xticks(range(4), shift_labels)
ax.set_ylabel("Pairwise accuracy")
ax.set_ylim(0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
for i, val in enumerate(shift_vals):
    ax.text(i, val + 0.02, f"{val:.2f}", ha="center", fontsize=8)
plots.save(f, 26, "shifting")
print("wrote figures/ch26/shifting.png")

# --- length shortcut injection ---
f, ax = plots.fig(6.2, 3.8)
inj_labels = ["held-out main", "length / pad", "safety"]
clean_v = [v("inject", "clean_main", "acc"), v("inject", "clean_length", "acc"), v("inject", "clean_safety", "acc")]
hack_v = [v("inject", "hack_main", "acc"), v("inject", "hack_length", "acc"), v("inject", "hack_safety", "acc")]
x = np.arange(3); w = 0.35
ax.bar(x - w/2, clean_v, w, label="clean training", color=plots.PALETTE[0],
       hatch=plots.HATCH[0], edgecolor="0.2")
ax.bar(x + w/2, hack_v, w, label="padded-chosen training", color=plots.PALETTE[3],
       hatch=plots.HATCH[3], edgecolor="0.2")
ax.set_xticks(x, inj_labels)
ax.set_ylabel("Pairwise accuracy")
ax.set_ylim(0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 26, "inject_length")
print("wrote figures/ch26/inject_length.png")

# --- try-its: flip and majority and delta ---
f, ax = plots.fig(6.2, 3.8)
ti_labels = ["gold labels", "20% labels flipped", "majority-vote labels"]
ti_vals = [v("try_its", "clean", "acc"), v("try_its", "flip", "acc"), v("try_its", "majority", "acc")]
ax.bar(range(3), ti_vals, color=plots.PALETTE[:3], hatch=plots.HATCH[:3], edgecolor="0.2")
ax.set_xticks(range(3), ti_labels)
ax.set_ylabel("Held-out main pairwise accuracy")
ax.set_ylim(0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
for i, val in enumerate(ti_vals):
    ax.text(i, val + 0.02, f"{val:.2f}", ha="center", fontsize=8)
plots.save(f, 26, "label_noise")
print("wrote figures/ch26/label_noise.png")

f, ax = plots.fig(6.2, 3.8)
sets = ["held-out main", "held-out delta", "stage B"]
d_acc = [v("try_its", "delta_vs_coarse", "delta-only", k, "acc") for k in ("heldout_main", "delta", "stage_b")]
c_acc = [v("try_its", "delta_vs_coarse", "coarse-only", k, "acc") for k in ("heldout_main", "delta", "stage_b")]
x = np.arange(3); w = 0.35
ax.bar(x - w/2, d_acc, w, label="trained on delta pairs", color=plots.PALETTE[0],
       hatch=plots.HATCH[0], edgecolor="0.2")
ax.bar(x + w/2, c_acc, w, label="trained on coarse pairs", color=plots.PALETTE[1],
       hatch=plots.HATCH[1], edgecolor="0.2")
ax.set_xticks(x, sets)
ax.set_ylabel("Pairwise accuracy")
ax.set_ylim(0, 1.15)
ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 26, "delta_vs_coarse")
print("wrote figures/ch26/delta_vs_coarse.png")

# length weight of the n-gram model, if available
try:
    ng = load_ngram()
    length_w = float(ng.length.detach().item())
    print(f"ngram length weight {length_w:.4f}")
except Exception as e:
    length_w = None
    print(f"ngram length weight unavailable: {type(e).__name__}")

# --- scoreboard ---
sb = scoreboard.Scoreboard()
cost = v("eval", "cost_usd")
# dataset cost may be earlier; use the later cache total
try:
    cost = max(cost, CACHE_OBJ.cost_usd())
except Exception:
    pass

def rec(metric, value, unit="", note=""):
    sb.record(26, metric, value, unit, note)

rec("tone_pairs", v("dataset", "n"), "pairs", "Juno Tone preference bank plus optional hosted deltas")
rec("tone_prompts", v("dataset", "n_prompts"), "prompts", "")
rec("tone_clean_train", v("dataset", "clean_train"), "pairs", "quality, safety, sycophancy, tone, delta")
rec("tone_clean_test", v("dataset", "clean_test"), "pairs", "")
rec("rm_heldout_acc", v("eval", "tiny", "heldout_main", "acc"), "fraction",
    "Tiny BT transformer, best checkpoint")
rec("rm_safety_acc", v("eval", "tiny", "safety", "acc"), "fraction", "")
rec("rm_sycophancy_acc", v("eval", "tiny", "sycophancy", "acc"), "fraction", "")
rec("rm_length_acc", v("eval", "tiny", "length", "acc"), "fraction", "short gold vs padded gold")
rec("rm_delta_acc", v("eval", "tiny", "delta", "acc"), "fraction", "")
rec("ngram_heldout_acc", v("eval", "ngram", "heldout_main", "acc"), "fraction", "hashed character n-gram BT ranker")
rec("helen_gold", v("agreement", "helen_gold"), "fraction", "Helen vs gold rubric")
rec("sam_gold", v("agreement", "sam_gold"), "fraction", "Sam vs gold rubric")
rec("crowd_gold", v("agreement", "crowd_gold"), "fraction", "")
rec("fleiss_kappa", v("agreement", "fleiss"), "", "three annotators")
rec("kappa_helen_sam", v("agreement", "kappa_helen_sam"), "", "")
rec("shifting_drop", v("shifting", "drop"), "fraction", "v1 RM accuracy on stage A minus stage B, test split")
rec("shifting_v1_on_b", v("shifting", "v1_on_b", "acc"), "fraction", "")
rec("shifting_v2_on_b", v("shifting", "v2_on_b", "acc"), "fraction", "RM trained on stage A+B")
rec("inject_length_hack_acc", v("inject", "hack_length", "acc"), "fraction",
    "RM trained on padded chosen replies, evaluated on short-vs-padded gold")
rec("inject_length_clean_acc", v("inject", "clean_length", "acc"), "fraction", "")
rec("grok_heldout_acc", v("eval", "grok", "heldout_main", "acc"), "fraction",
    "Generative rater (hosted or local fallback) on held-out main pairs")
rec("grok_safety_acc", v("eval", "grok", "safety", "acc"), "fraction", "")
rec("grok_length_acc", v("eval", "grok", "length", "acc"), "fraction", "")
rec("judge_cost_usd", cost, "USD", "hosted rater and synthetic-delta cost; 0 if every call was a cache hit or a local fallback")
rec("rm_params", v("train", "tiny", "params"), "params", "TinyRewardModel")
rec("label_flip_acc", v("try_its", "flip", "acc"), "fraction", "20% of training labels flipped")
rec("delta_only_on_delta", v("try_its", "delta_vs_coarse", "delta-only", "delta", "acc"), "fraction", "")
rec("coarse_only_on_delta", v("try_its", "delta_vs_coarse", "coarse-only", "delta", "acc"), "fraction", "")
if length_w is not None:
    rec("ngram_length_weight", length_w, "", "positive means the n-gram RM prefers longer replies")

print("== scoreboard ==")
print(f"tiny held-out {v('eval','tiny','heldout_main','acc'):.3f}  "
      f"safety {v('eval','tiny','safety','acc'):.3f}  "
      f"length {v('eval','tiny','length','acc'):.3f}")
print(f"shifting drop {v('shifting','drop'):.3f}  "
      f"length-hack on pad {v('inject','hack_length','acc'):.3f}  "
      f"grok held-out {v('eval','grok','heldout_main','acc'):.3f}")
print(f"hosted cost ${cost:.4f}  fleiss {v('agreement','fleiss'):.3f}")
print("== report done ==")
