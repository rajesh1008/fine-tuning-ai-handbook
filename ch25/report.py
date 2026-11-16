"""Tables, figures and scoreboard rows for Chapter 25."""
import json
from common import *
from kiln import plots, scoreboard

R = results()


def v(key, *path, default=None):
    x = R[key]["value"]
    for p in path:
        x = x[p]
    return x


def hist_xy(key, x_i=0, y_i=1, skip_none=False):
    h = v(key, "hist")
    xs, ys = [], []
    for row in h:
        if skip_none and row[y_i] is None:
            continue
        xs.append(row[x_i]); ys.append(row[y_i])
    return xs, ys


def hist_eval(key, y_i):
    """Only rows where an evaluation was logged (y is not None)."""
    return hist_xy(key, 0, y_i, skip_none=True)


print("== report ==")

# --- variance plot ---
kinds = ("none", "mean", "group", "gae")
labels = {"none": "no baseline", "mean": "batch mean", "group": "group mean", "gae": "GAE"}
f, ax = plots.fig(6.2, 3.8)
vals = [v("variance", k, "var") for k in kinds]
bars = ax.bar(range(len(kinds)), vals, color=plots.PALETTE[:4], hatch=plots.HATCH[:4], edgecolor="0.2")
ax.set_xticks(range(len(kinds)), [labels[k] for k in kinds])
ax.set_ylabel(r"$E\|g - \bar g\|^2$")
ax.set_xlabel("Advantage estimator, same 48 rollout batches")
for i, k in enumerate(kinds):
    ax.text(i, vals[i], f"  {v('variance', k, 'ratio'):.2f}×", ha="center", va="bottom", fontsize=8)
plots.save(f, 25, "variance_bars")
print("wrote figures/ch25/variance_bars.png")

# --- learning: reward ---
f, ax = plots.fig(6.2, 3.8)
for i, k in enumerate(kinds):
    xs, ys = hist_xy(f"learn-{k}", 0, 1)
    # smooth a little by a 5-step running mean for the noisy per-step reward
    win = 5
    sm = [sum(ys[max(0, j-win+1):j+1]) / (j - max(0, j-win+1) + 1) for j in range(len(ys))]
    ax.plot(xs, sm, label=labels[k], lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel("Mean shifted reward (5-step average)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "learn_reward")
print("wrote figures/ch25/learn_reward.png")

# --- learning: greedy accuracy ---
f, ax = plots.fig(6.2, 3.8)
for i, k in enumerate(kinds):
    xs, ys = hist_eval(f"learn-{k}", 3)   # greedy all
    ax.plot(xs, ys, label=labels[k] + " (all)", lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel("Held-out greedy exact match")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "learn_accuracy")
print("wrote figures/ch25/learn_accuracy.png")

# --- carry accuracy ---
f, ax = plots.fig(6.2, 3.8)
for i, k in enumerate(kinds):
    xs, ys = hist_eval(f"learn-{k}", 4)
    ax.plot(xs, ys, label=labels[k], lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel("Held-out greedy exact match, carry pairs")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "learn_carry")
print("wrote figures/ch25/learn_carry.png")

# --- KL ---
f, ax = plots.fig(6.2, 3.8)
for i, (key, lab) in enumerate((("kl-off", r"$\beta=0$"), ("kl-on", r"$\beta=0.05$"))):
    xs, ys = hist_eval(key, 6)  # kl_eval
    ax.plot(xs, ys, label=lab, lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel(r"KL$(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$ on held-out prompts")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "kl_eval")
print("wrote figures/ch25/kl_eval.png")

# --- hot LR versus working LR ---
f, ax = plots.fig(6.2, 3.8)
for i, (key, lab) in enumerate((
    ("kl-off", r"$3e-5$, no KL"),
    ("kl-on", r"$3e-5$, beta 0.05"),
    ("kl-hot-off", r"$3e-4$, no KL"),
    ("kl-hot-on", r"$3e-4$, beta 0.05"),
)):
    xs, ys = hist_eval(key, 3)
    ax.plot(xs, ys, label=lab, lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel("Held-out greedy exact match")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "kl_hot_accuracy")
print("wrote figures/ch25/kl_hot_accuracy.png")

# --- loose reward ramble ---
f, ax = plots.fig(6.2, 3.8)
for i, (key, lab) in enumerate((("kl-loose-off", r"loose, beta=0"), ("kl-loose-on", r"loose, beta=0.05"))):
    h = v(key, "hist")
    yi = 9 if len(h[0]) > 9 else 7
    xs, ys = [row[0] for row in h], [row[yi] for row in h]
    win = 5
    sm = [sum(ys[max(0, j-win+1):j+1]) / (j - max(0, j-win+1) + 1) for j in range(len(ys))]
    ax.plot(xs, sm, label=lab, lw=1.6, **plots.STYLES[i])
ax.set_xlabel("RL step")
ax.set_ylabel("Characters after the first newline (5-step average)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "loose_length")
print("wrote figures/ch25/loose_length.png")

# --- confident reward ---
f, ax = plots.fig(6.2, 3.8)
xs, ent = hist_eval("confident", 5)
_, acc = hist_eval("confident", 3)
ax.plot(xs, ent, label="entropy (nats/token)", lw=1.6, **plots.STYLES[0])
ax.plot(xs, acc, label="greedy exact match", lw=1.6, **plots.STYLES[1])
ax.set_xlabel("RL step")
ax.set_ylabel("Confidence-only reward")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "confident")
print("wrote figures/ch25/confident.png")

# --- injection ---
f, ax = plots.fig(6.2, 3.8)
# compare sign-error reward against the healthy group run (same start)
for i, (key, lab, yi) in enumerate((
    ("inject-sign", "sign error in the advantage", 1),
    ("learn-group", "group baseline, sign correct", 1),
    ("inject-nostop", "missing stop-gradient (GAE)", 1),
)):
    xs, ys = hist_xy(key, 0, yi)
    win = 5
    sm = [sum(ys[max(0, j-win+1):j+1]) / (j - max(0, j-win+1) + 1) for j in range(len(ys))]
    ax.plot(xs, sm, label=lab, lw=1.6, **plots.STYLES[i % 4])
ax.set_xlabel("RL step")
ax.set_ylabel("Mean shifted reward (5-step average)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 25, "inject")
print("wrote figures/ch25/inject.png")

# --- scoreboard ---
sb = scoreboard.Scoreboard()
sb.record(25, "sft_greedy_all", v("sft", "greedy")[0], "fraction", "ch14 clerk-SFT Wren, 500 held-out pairs")
sb.record(25, "sft_greedy_carry", v("sft", "greedy")[1], "fraction", "carry slice of the 500 held-out pairs")
sb.record(25, "sft_notes_loss", v("sft", "notes"), "nats/byte", "Juniper notes val loss at the SFT start")
sb.record(25, "grad_var_none", v("variance", "none", "var"), "", "E||g-mean||^2, shifted reward, 48 draws")
sb.record(25, "grad_var_mean", v("variance", "mean", "var"), "", "batch-mean baseline")
sb.record(25, "grad_var_group", v("variance", "group", "var"), "", "group-mean baseline")
sb.record(25, "grad_var_gae", v("variance", "gae", "var"), "", "GAE with a warmed critic")
sb.record(25, "grad_var_ratio_group", v("variance", "group", "ratio"), "ratio", "group / none")
for k in kinds:
    sb.record(25, f"rl_{k}_greedy_all", v(f"learn-{k}", "final")[0], "fraction", f"{k} after 80 steps")
    sb.record(25, f"rl_{k}_greedy_carry", v(f"learn-{k}", "final")[1], "fraction", f"{k} carry after 80 steps")
sb.record(25, "kl_off_eval", v("kl-off", "kl_eval"), "", "KL to SFT reference, beta=0")
sb.record(25, "kl_on_eval", v("kl-on", "kl_eval"), "", "KL to SFT reference, beta=0.05, lr 3e-5")
sb.record(25, "kl_off_greedy", v("kl-off", "final")[0], "fraction", "lr 3e-5, beta=0")
sb.record(25, "kl_on_greedy", v("kl-on", "final")[0], "fraction", "lr 3e-5, beta=0.05")
sb.record(25, "kl_hot_off_eval", v("kl-hot-off", "kl_eval"), "", "lr 3e-4, beta=0")
sb.record(25, "kl_hot_on_eval", v("kl-hot-on", "kl_eval"), "", "lr 3e-4, beta=0.05")
sb.record(25, "kl_hot_off_greedy", v("kl-hot-off", "final")[0], "fraction", "collapsed run, no KL")
sb.record(25, "kl_hot_on_greedy", v("kl-hot-on", "final")[0], "fraction", "collapsed run, beta=0.05")
sb.record(25, "kl_loose_off_len", v("kl-loose-off", "length"), "tokens", "loose reward, beta=0, all tokens")
sb.record(25, "kl_loose_on_len", v("kl-loose-on", "length"), "tokens", "loose reward, beta=0.05, all tokens")
sb.record(25, "kl_loose_off_ramble", v("kl-loose-off", "ramble"), "chars", "chars after first newline, beta=0")
sb.record(25, "kl_loose_on_ramble", v("kl-loose-on", "ramble"), "chars", "chars after first newline, beta=0.05")
sb.record(25, "confident_start_entropy", v("confident", "start_entropy"), "nats/token", "")
sb.record(25, "confident_entropy", v("confident", "entropy"), "nats/token", "after 80 confidence-only steps")
sb.record(25, "confident_greedy_all", v("confident", "final")[0], "fraction", "")
sb.record(25, "inject_sign_delta", v("inject-sign", "final")[0] - v("inject-sign", "start")[0],
          "fraction", "change in greedy all after flipping the advantage sign")
sb.record(25, "inject_nostop_greedy_all", v("inject-nostop", "final")[0], "fraction", "GAE without stop-gradient")

# summary lines that the chapter can {{out}}
print(f"start greedy all {v('sft','greedy')[0]:.3f}  carry {v('sft','greedy')[1]:.3f}  notes {v('sft','notes'):.3f}")
print("variance ratios  " + "  ".join(f"{k} {v('variance', k, 'ratio'):.3f}" for k in kinds))
print("final greedy     " + "  ".join(f"{k} {v(f'learn-{k}','final')[0]:.3f}" for k in kinds))
print("final carry      " + "  ".join(f"{k} {v(f'learn-{k}','final')[1]:.3f}" for k in kinds))
print(f"kl_eval off {v('kl-off','kl_eval'):.4f}  on {v('kl-on','kl_eval'):.4f}")
print(f"kl_hot off {v('kl-hot-off','kl_eval'):.4f} greedy {v('kl-hot-off','final')[0]:.3f}  on {v('kl-hot-on','kl_eval'):.4f} greedy {v('kl-hot-on','final')[0]:.3f}")
print(f"loose ramble off {v('kl-loose-off','ramble'):.2f}  on {v('kl-loose-on','ramble'):.2f}  "
      f"len off {v('kl-loose-off','length'):.2f}  on {v('kl-loose-on','length'):.2f}")
print(f"confident entropy {v('confident','start_entropy'):.3f} -> {v('confident','entropy'):.3f}  "
      f"greedy {v('confident','start')[0]:.3f} -> {v('confident','final')[0]:.3f}")
print(f"inject sign greedy {v('inject-sign','start')[0]:.3f} -> {v('inject-sign','final')[0]:.3f}")
print(f"inject nostop greedy {v('inject-nostop','start')[0]:.3f} -> {v('inject-nostop','final')[0]:.3f}")
print("scoreboard updated")
