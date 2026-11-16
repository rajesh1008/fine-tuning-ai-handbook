"""Compare every Chapter 16 run, draw the figures, and record the scoreboard."""
from common import *
import numpy as np
from kiln import plots
from kiln.train import hparams as hp
from kiln.scoreboard import Scoreboard

R = results()

def val(key, *path, default=None):
    cur = R.get(key, {}).get("value")
    if cur is None:
        return default
    for p in path:
        cur = cur[p]
    return cur

def score_line(lab, key):
    if key not in R:
        return None
    v = R[key]["value"]; s = v["score"]
    return (f"{lab:28s} {v.get('secs', 0):5d} {s['format']:5.2f} {s['S']:5.2f} {s['O']:5.2f} "
            f"{s['A']:5.2f} {s['P']:5.2f} {s['all']:5.2f} {s['stopped']:5.2f} "
            f"{v['hist'][-1]['loss']:6.3f}")

rows = [
    ("lr 1e-4, cosine", "lr_1e-4"),
    ("lr 3e-4, cosine", "lr_3e-4"),
    ("lr 1e-3, cosine (default)", "lr_1e-3"),
    ("lr 3e-3, cosine", "lr_3e-3"),
    ("lr 1e-2, cosine", "lr_1e-2"),
    ("cosine, no warm-up", "cosine_nowarm"),
    ("linear + warm-up", "linear"),
    ("constant + warm-up", "constant"),
    ("constant, no warm-up", "constant_nowarm"),
    ("accum 8, token-weighted", "accum_correct"),
    ("batch 8, no accum", "large_batch"),
    ("accum 8, no divide (bug)", "accum_bug"),
    ("accum 8, micro-batch mean", "accum_micro"),
    ("AdamW 8-bit moments", "adamw8bit"),
    ("Muon + AdamW", "muon"),
    ("early stop, train loss<0.30", "inject"),
    ("early stop, val patience 2", "early_val"),
    ("LoRA r=16, lr 1e-3", "lora_1e-3"),
    ("LoRA r=16, lr 3e-3", "lora_3e-3"),
    ("LoRA r=16, lr 1e-2", "lora_1e-2"),
    ("AdamW, weight decay 0.1", "wd_0.1"),
    ("AdamW, seed 0 repeat", "seed0_repeat"),
    ("AdamW, seed 1", "seed1"),
]

print("== compare ==")
print(f"{'run':28s} {'secs':>5s} {'fmt':>5s} {'S':>5s} {'O':>5s} {'A':>5s} {'P':>5s} {'all':>5s} {'stop':>5s} {'loss':>6s}")
for lab, k in rows:
    line = score_line(lab, k)
    if line:
        print(line)

if "math" in R:
    m = R["math"]["value"]
    print("== math-summary ==")
    print(f"token_weighted {m['token']:.3f}  micro_mean {m['micro']:.3f}  "
          f"no_divide {m['none']:.3f}  logged_sum {m['logged_sum']:.3f}")

if "opt_memory" in R:
    o = R["opt_memory"]["value"]
    print("== memory ==")
    print(f"params {o['params']:,}  adamw {o['adamw']:,}  adamw8bit {o['adamw8bit']:,}  muon {o['muon']:,}")

# Seed comparison
if "lr_1e-3" in R and "seed0_repeat" in R:
    a = [h["loss"] for h in R["lr_1e-3"]["value"]["hist"]]
    b = [h["loss"] for h in R["seed0_repeat"]["value"]["hist"]]
    n = min(len(a), len(b))
    max_diff = max(abs(x - y) for x, y in zip(a[:n], b[:n]))
    all0 = R["lr_1e-3"]["value"]["score"]["all"]
    all0r = R["seed0_repeat"]["value"]["score"]["all"]
    print("== seeds ==")
    print(f"seed0_max_loss_diff {max_diff:.6f}  all_fields {all0:.3f} vs {all0r:.3f}")
    if "seed1" in R:
        all1 = R["seed1"]["value"]["score"]["all"]
        print(f"seed1_all_fields {all1:.3f}  delta_vs_seed0 {all1 - all0:.3f}")

# --- figures ---
# 1. Schedule shapes (no training required)
f, ax = plots.fig(6, 4)
xs = list(range(60))
for i, (kind, warm, lab) in enumerate([
        ("cosine", 6, "cosine, 6-step warm-up"),
        ("cosine", 0, "cosine, no warm-up"),
        ("linear", 6, "linear, 6-step warm-up"),
        ("constant", 6, "constant, 6-step warm-up")]):
    ys = [hp.lr_at(s, 60, 1e-3, warm, kind) for s in xs]
    ax.plot(xs, ys, label=lab, **plots.STYLES[i])
ax.set_xlabel("optimiser step"); ax.set_ylabel("learning rate")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 16, "schedule_shapes")

# 2. LR sweep
f, ax = plots.fig(6, 4)
keys = ["lr_1e-4", "lr_3e-4", "lr_1e-3", "lr_3e-3", "lr_1e-2"]
rates = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
present = [(r, k) for r, k in zip(rates, keys) if k in R]
if present:
    ax.plot([r for r, _ in present], [R[k]["value"]["score"]["all"] for _, k in present],
            label="all four fields", **plots.STYLES[0])
    ax.plot([r for r, _ in present], [R[k]["value"]["score"]["format"] for _, k in present],
            label="format valid", **plots.STYLES[1])
    ax.set_xscale("log"); ax.set_xlabel("peak learning rate"); ax.set_ylabel("held-out accuracy")
    ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, fontsize=8)
    plots.save(f, 16, "lr_sweep")

# 3. Loss curves by schedule
f, ax = plots.fig(6, 4)
for i, (lab, k) in enumerate([
        ("cosine + warm-up", "lr_1e-3"),
        ("cosine, no warm-up", "cosine_nowarm"),
        ("linear + warm-up", "linear"),
        ("constant + warm-up", "constant")]):
    if k not in R:
        continue
    h = R[k]["value"]["hist"]
    ax.plot([x["step"] for x in h], [x["loss"] for x in h], label=lab, **plots.STYLES[i])
ax.set_xlabel("optimiser step"); ax.set_ylabel("token-weighted training loss")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 16, "schedules")

# 4. Accumulation: end scores and first-step grad norms
f, ax = plots.fig(6, 4)
acc_rows = [("token-weighted\naccum 8", "accum_correct"),
            ("single batch\nof 8", "large_batch"),
            ("no divide\n(bug)", "accum_bug"),
            ("micro-batch\nmeans", "accum_micro")]
acc_rows = [(l, k) for l, k in acc_rows if k in R]
if acc_rows:
    x = np.arange(len(acc_rows)); w = 0.35
    alls = [R[k]["value"]["score"]["all"] for _, k in acc_rows]
    fmts = [R[k]["value"]["score"]["format"] for _, k in acc_rows]
    ax.bar(x - w/2, alls, w, label="all four fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.bar(x + w/2, fmts, w, label="format valid", color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_xticks(x, [l for l, _ in acc_rows], fontsize=8)
    ax.set_ylabel("held-out accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 16, "accum_scores")

# 5. First-step gradient norms under accumulation
f, ax = plots.fig(6, 4)
if acc_rows:
    norms = [R[k]["value"]["hist"][0]["grad"] for _, k in acc_rows]
    ax.bar(np.arange(len(acc_rows)), norms, color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.set_xticks(np.arange(len(acc_rows)), [l for l, _ in acc_rows], fontsize=8)
    ax.set_ylabel("pre-clip gradient L2 norm, first step")
    plots.save(f, 16, "accum_grads")

# 6. Optimiser comparison
f, ax = plots.fig(6, 4)
opt_rows = [("AdamW", "lr_1e-3"), ("8-bit AdamW", "adamw8bit"), ("Muon + AdamW", "muon")]
opt_rows = [(l, k) for l, k in opt_rows if k in R]
if opt_rows:
    x = np.arange(5); w = 0.8 / len(opt_rows)
    for i, (lab, k) in enumerate(opt_rows):
        s = R[k]["value"]["score"]
        ax.bar(x + (i - (len(opt_rows) - 1) / 2) * w,
               [s[f] for f in ["S", "O", "A", "P", "all"]], w, label=lab,
               color=plots.PALETTE[i], hatch=plots.HATCH[i])
    ax.set_xticks(x, ["S", "O", "A", "P", "all four"])
    ax.set_ylabel("exact-match accuracy, 64 held-out")
    ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=8)
    plots.save(f, 16, "optimizers")

# 7. Early stopping: inject curve vs default loss
f, ax = plots.fig(6, 4)
if "inject" in R and R["inject"]["value"]["curve"]:
    pts = R["inject"]["value"]["curve"]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], label="all fields (train-loss stop)", **plots.STYLES[0])
    ax.plot([p[0] for p in pts], [p[2] for p in pts], label="format (train-loss stop)", **plots.STYLES[1])
    stop = R["inject"]["value"].get("stopped_at")
    if stop:
        ax.axvline(stop, color=plots.PALETTE[3], ls="--", lw=1.4, label=f"stopped at step {stop}")
if "early_val" in R and R["early_val"]["value"].get("curve"):
    pts = R["early_val"]["value"]["curve"]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], label="all fields (val patience)", **plots.STYLES[2])
ax.set_xlabel("optimiser step"); ax.set_ylabel("held-out accuracy, 32 dictations")
ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, fontsize=8)
plots.save(f, 16, "early_stop")

# 8. LoRA learning rates
f, ax = plots.fig(6, 4)
lora_pairs = [(1e-3, "lora_1e-3"), (3e-3, "lora_3e-3"), (1e-2, "lora_1e-2")]
# also show full FT at 1e-3 as a reference line
lora_present = [(r, k) for r, k in lora_pairs if k in R]
if lora_present:
    ax.plot([r for r, _ in lora_present], [R[k]["value"]["score"]["all"] for _, k in lora_present],
            label="LoRA r=16, all fields", **plots.STYLES[0])
    ax.plot([r for r, _ in lora_present], [R[k]["value"]["score"]["format"] for _, k in lora_present],
            label="LoRA r=16, format", **plots.STYLES[1])
    if "lr_1e-3" in R:
        ax.axhline(R["lr_1e-3"]["value"]["score"]["all"], color=plots.PALETTE[2], ls=":", lw=1.8,
                   label="full FT, lr 1e-3, all fields")
    ax.set_xscale("log"); ax.set_xlabel("peak learning rate")
    ax.set_ylabel("held-out accuracy"); ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 16, "lora_lr")

print("wrote figures/ch16/*.png")

sb = Scoreboard()
# Re-read happens inside Scoreboard.__init__
def rec(metric, key, field, unit, note):
    if key in R:
        v = R[key]["value"]
        if field == "all" or field in v["score"]:
            sb.record(16, metric, v["score"][field] if field in v["score"] or field in ("all", "format") else v[field],
                      unit, note)

if "lr_1e-4" in R:
    sb.record(16, "scribe_all_fields_lr_1e-4", R["lr_1e-4"]["value"]["score"]["all"], "fraction",
              "Pythia-14M full SFT, cosine, 6-step warm-up, 60 steps")
if "lr_3e-4" in R:
    sb.record(16, "scribe_all_fields_lr_3e-4", R["lr_3e-4"]["value"]["score"]["all"], "fraction",
              "same run at peak lr 3e-4")
if "lr_1e-3" in R:
    sb.record(16, "scribe_all_fields_lr_1e-3", R["lr_1e-3"]["value"]["score"]["all"], "fraction",
              "same run at peak lr 1e-3, chapter default")
if "lr_3e-3" in R:
    sb.record(16, "scribe_all_fields_lr_3e-3", R["lr_3e-3"]["value"]["score"]["all"], "fraction",
              "same run at peak lr 3e-3")
if "accum_correct" in R:
    sb.record(16, "scribe_all_fields_accum_token", R["accum_correct"]["value"]["score"]["all"], "fraction",
              "micro-batch 1, accum 8, token-weighted loss")
if "accum_bug" in R:
    sb.record(16, "scribe_all_fields_accum_nodivide", R["accum_bug"]["value"]["score"]["all"], "fraction",
              "same window, each micro-batch mean backwarded unscaled")
if "accum_bug" in R and "accum_correct" in R:
    g_bug = R["accum_bug"]["value"]["hist"][0]["grad"]
    g_ok = R["accum_correct"]["value"]["hist"][0]["grad"]
    sb.record(16, "accum_bug_first_grad_ratio", round(g_bug / g_ok, 3) if g_ok else None, "ratio",
              "first-step pre-clip grad norm, no-divide / token-weighted")
if "muon" in R:
    sb.record(16, "scribe_all_fields_muon", R["muon"]["value"]["score"]["all"], "fraction",
              "Muon on hidden 2-D weights, AdamW on the rest, lr 1e-3")
if "adamw8bit" in R:
    sb.record(16, "scribe_all_fields_adamw8bit", R["adamw8bit"]["value"]["score"]["all"], "fraction",
              "AdamW with int8 block-quantised moments")
if "inject" in R:
    sb.record(16, "scribe_all_fields_early_train_loss", R["inject"]["value"]["score"]["all"], "fraction",
              "injected failure: stop when train loss < 0.30")
    if R["inject"]["value"].get("stopped_at") is not None:
        sb.record(16, "early_stop_train_loss_step", R["inject"]["value"]["stopped_at"], "steps",
                  "step where train loss first fell below 0.30")
if "lora_1e-2" in R:
    sb.record(16, "scribe_all_fields_lora_lr_1e-2", R["lora_1e-2"]["value"]["score"]["all"], "fraction",
              "LoRA r=16 at 10x the full-FT learning rate")
if "math" in R:
    sb.record(16, "accum_micro_minus_token", round(R["math"]["value"]["micro"] - R["math"]["value"]["token"], 3),
              "", "toy example: two micro-batches of 4 and 12 tokens")
print("scoreboard: chapter 16 rows recorded")
