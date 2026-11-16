"""Compare every Chapter 18 run, draw the figures, and record the scoreboard."""
from common import *
import math
import numpy as np
from kiln import plots
from kiln.scoreboard import Scoreboard

R = results()


def val(key, *path, default=None):
    cur = R.get(key, {}).get("value")
    if cur is None:
        return default
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


def score_of(key):
    v = R.get(key, {}).get("value") or {}
    sc = v.get("score") or {}
    return sc.get("all", 0), sc.get("format", 0), v.get("trainable", 0), v.get("frac", 0), v.get("secs", 0)


print("== compare ==")
hdr = f"{'run':22s} {'all':>6s} {'fmt':>6s} {'params':>10s} {'frac':>7s} {'secs':>5s} {'gap':>9s}"
print(hdr)
rows = [
    ("full SFT", "full"),
    ("PEFT r=16", "peft_r16"),
    ("scratch r=1", "rank_1"),
    ("scratch r=2", "rank_2"),
    ("scratch r=4", "rank_4"),
    ("scratch r=8", "rank_8"),
    ("scratch r=16", "rank_16"),
    ("scratch r=32", "rank_32"),
    ("scratch r=64", "rank_64"),
    ("attn only r=16", "attn_r16"),
    ("attn only r=43", "attn_r43"),
    ("alpha 8", "alpha_8"),
    ("alpha 16", "alpha_16"),
    ("alpha 64", "alpha_64"),
    ("rsLoRA alpha 32", "rslora_a32"),
    ("rsLoRA alpha 8", "rslora_a8"),
    ("LoRA+ x16", "loraplus_16"),
    ("LoRA+ x4", "loraplus_4"),
    ("PiSSA", "pissa"),
    ("VeRA", "vera"),
    ("inject nonzero B", "inject"),
    ("wrong scale", "wrong_scale"),
    ("LoRA at SFT lr", "lora_lr_sft"),
]
for lab, k in rows:
    if k not in R:
        continue
    v = R[k]["value"]
    sc = v.get("score") or {}
    print(f"{lab:22s} {sc.get('all', 0):6.3f} {sc.get('format', 0):6.3f} "
          f"{v.get('trainable', 0):10,d} {100 * v.get('frac', 0):6.1f}% "
          f"{v.get('secs', 0):5d} {v.get('gap_train', 0):9.2e}")

print("== init-checks ==")
for lab, k in rows:
    if k not in R:
        continue
    v = R[k]["value"]
    if v.get("kind") == "full":
        continue
    print(f"{lab:22s} init_vs_base {v.get('init_vs_base', 0):.3e}  "
          f"gap_init {v.get('gap_init', 0):.3e}  gap_train {v.get('gap_train', 0):.3e}")

# ----- figures -----
# 1. Rank sweep
f, ax = plots.fig(6, 4)
ranks, alls, fmts = [], [], []
for r in (1, 2, 4, 8, 16, 32, 64):
    a, fmt, *_ = score_of(f"rank_{r}")
    ranks.append(r); alls.append(a); fmts.append(fmt)
ax.plot(ranks, alls, **plots.STYLES[0], label="all-fields")
ax.plot(ranks, fmts, **plots.STYLES[1], label="format")
if "full" in R:
    fa, ff, *_ = score_of("full")
    ax.axhline(fa, color=plots.PALETTE[0], ls=":", lw=1.2, label=f"full SFT all-fields {fa:.3f}")
    ax.axhline(ff, color=plots.PALETTE[1], ls=":", lw=1.2, label=f"full SFT format {ff:.3f}")
ax.set_xscale("log", base=2)
ax.set_xticks(ranks, [str(r) for r in ranks])
ax.set_xlabel("LoRA rank")
ax.set_ylabel("held-out score")
ax.set_ylim(-0.05, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "rank_sweep")

# 2. Targets ablation
f, ax = plots.fig(6, 4)
trows = [("full SFT", "full"), ("all-linear r=16", "rank_16"),
         ("attention r=16", "attn_r16"), ("attention r=43", "attn_r43")]
labs, aval, fval, pval = [], [], [], []
for lab, k in trows:
    if k not in R:
        continue
    a, fmt, ntr, frac, _ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt); pval.append(ntr)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=8)
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "targets")

# 3. Scaling / alpha
f, ax = plots.fig(6, 4)
srows = [(r"$\alpha$=8, $\alpha/r$=0.5", "alpha_8"),
         (r"$\alpha$=16, $\alpha/r$=1", "alpha_16"),
         (r"$\alpha$=32, $\alpha/r$=2", "rank_16"),
         (r"$\alpha$=64, $\alpha/r$=4", "alpha_64"),
         (r"rsLoRA $\alpha$=8", "rslora_a8"),
         (r"rsLoRA $\alpha$=32", "rslora_a32")]
labs, aval, fval = [], [], []
for lab, k in srows:
    if k not in R:
        continue
    a, fmt, *_ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=7, rotation=20, ha="right")
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "scaling")

# 4. Variants
f, ax = plots.fig(6, 4)
vrows = [("LoRA r=16", "rank_16"), ("PEFT r=16", "peft_r16"),
         ("LoRA+ x4", "loraplus_4"), ("LoRA+ x16", "loraplus_16"),
         ("PiSSA", "pissa"), ("VeRA", "vera"),
         ("full SFT", "full")]
labs, aval, fval = [], [], []
for lab, k in vrows:
    if k not in R:
        continue
    a, fmt, *_ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=7, rotation=20, ha="right")
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "variants")

# 5. Injected failure vs correct init, plus wrong scaling and SFT-rate LoRA
f, ax = plots.fig(6, 4)
irows = [("zero-B (correct)", "rank_16"), ("nonzero B", "inject"),
         ("scale = " + r"$\alpha$", "wrong_scale"), ("LoRA at $3\\times10^{-4}$", "lora_lr_sft")]
labs, aval, fval = [], [], []
for lab, k in irows:
    if k not in R:
        continue
    a, fmt, *_ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=8)
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "inject")

# 6. Trainable parameter count against rank
f, ax = plots.fig(6, 4)
rks, params = [], []
for r in (1, 2, 4, 8, 16, 32, 64):
    _, _, ntr, frac, _ = score_of(f"rank_{r}")
    rks.append(r); params.append(ntr / 1e3)
ax.plot(rks, params, **plots.STYLES[0], label="all-linear LoRA")
if "attn_r16" in R:
    ax.scatter([16], [score_of("attn_r16")[2] / 1e3], color=plots.PALETTE[1], marker="s",
               zorder=3, label="attention-only r=16")
if "attn_r43" in R:
    ax.scatter([43], [score_of("attn_r43")[2] / 1e3], color=plots.PALETTE[2], marker="^",
               zorder=3, label="attention-only r=43")
if "full" in R:
    ax.axhline(score_of("full")[2] / 1e3, color=plots.PALETTE[3], ls=":", lw=1.2,
               label=f"full SFT {score_of('full')[2]/1e6:.1f}M")
if "vera" in R:
    ax.scatter([16], [score_of("vera")[2] / 1e3], color=plots.PALETTE[4 % len(plots.PALETTE)],
               marker="D", zorder=3, label="VeRA r=16")
ax.set_xlabel("rank")
ax.set_ylabel("trainable parameters (thousands)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 18, "params")

print("wrote figures/ch18/*.png")

# ----- scoreboard (re-read inside Scoreboard) -----
sb = Scoreboard()
if "full" in R:
    sb.record(18, "scribe_all_fields_full_sft", val("full", "score", "all"), "fraction",
              "Pythia-14M full SFT, lr 3e-4, 60 steps, Chapter 16/17 recipe")
if "rank_16" in R:
    sb.record(18, "scribe_all_fields_lora_r16", val("rank_16", "score", "all"), "fraction",
              "from-scratch LoRA r=16, alpha=32, all-linear, lr 3e-3")
    sb.record(18, "lora_r16_trainable_frac", val("rank_16", "frac"), "fraction",
              "all-linear LoRA r=16 on Pythia-14M")
    sb.record(18, "lora_merge_gap", val("rank_16", "gap_train"), "",
              "max absolute logit difference after merging the r=16 adapter")
if "peft_r16" in R:
    sb.record(18, "scribe_all_fields_peft_r16", val("peft_r16", "score", "all"), "fraction",
              "Hugging Face PEFT LoRA, same r, alpha, targets and learning rate")
if "attn_r16" in R:
    sb.record(18, "scribe_all_fields_attn_r16", val("attn_r16", "score", "all"), "fraction",
              "attention-only LoRA r=16")
if "attn_r43" in R:
    sb.record(18, "scribe_all_fields_attn_r43", val("attn_r43", "score", "all"), "fraction",
              "attention-only LoRA r=43, parameter-matched to all-linear r=16")
if "inject" in R:
    sb.record(18, "scribe_all_fields_nonzero_B", val("inject", "score", "all"), "fraction",
              "injected failure: B Kaiming-initialised rather than zero")
    sb.record(18, "nonzero_B_init_vs_base", val("inject", "init_vs_base"), "",
              "max absolute logit difference from the base model at step 0")
# best rank in the sweep, recorded after we know the numbers
best_r, best_all = None, -1
for r in (1, 2, 4, 8, 16, 32, 64):
    a = val(f"rank_{r}", "score", "all")
    if a is not None and a > best_all:
        best_r, best_all = r, a
if best_r is not None:
    sb.record(18, "scribe_all_fields_best_rank", best_all, "fraction",
              f"best all-fields in the rank sweep, r={best_r}")
print("scoreboard: chapter 18 rows recorded")
