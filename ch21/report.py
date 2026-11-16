"""Tables, figures and scoreboard rows for Chapter 21."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, results
from kiln import plots
from kiln.scoreboard import Scoreboard
import numpy as np

R = results()


def V(key):
    return R[key]["value"]


def losses(run):
    xs, ys = [], []
    for h in run["hist"]:
        if h.get("loss") is not None and math.isfinite(float(h["loss"])):
            xs.append(int(h["step"]))
            ys.append(float(h["loss"]))
    return xs, ys


def first_nonfinite(run):
    for h in run["hist"]:
        loss, grad = h.get("loss"), h.get("grad")
        bad_l = loss is None or not math.isfinite(float(loss)) if loss is not None else False
        # None loss with finite flag false
        if h.get("finite") is False or (loss is not None and not math.isfinite(float(loss))):
            return int(h["step"])
        if grad is not None and not math.isfinite(float(grad)):
            return int(h["step"])
    return None


def alerts_of(key):
    return [a["kind"] for a in V(key).get("alerts") or []]


# ----- printed tables -----
print("== monitor-summary ==")
rows = [
    "healthy", "template-mismatch", "template-mismatch-fix",
    "exploding-accum", "exploding-accum-fix", "nan", "nan-fix",
    "loss-spike", "loss-spike-fix", "dead-adapter", "dead-adapter-fix",
    "label-leakage", "label-leakage-fix",
]
print(f"{'run':28s} {'first':>8s} {'last':>8s} alerts")
for k in rows:
    r = V(k)
    fl = r.get("first_loss")
    ll = r.get("last_loss")
    fs = f"{fl:.3f}" if fl is not None else "nan"
    ls = f"{ll:.3f}" if ll is not None else "nan"
    kinds = ",".join(alerts_of(k)) or "none"
    print(f"{k:28s} {fs:>8s} {ls:>8s} {kinds}")

print("== template-scores ==")
tm, tf = V("template-mismatch"), V("template-mismatch-fix")
for name, run, score in (
    ("mismatch infer (Alpaca)", tm, tm.get("score")),
    ("mismatch same weights, train template", tm, tm.get("score_train_tmpl")),
    ("fix infer (train template)", tf, tf.get("score")),
):
    if score:
        print(f"{name}: format {score['format']}  all {score['all']}  "
              f"stopped {score['stopped']}  hashes train={run['train_template_hash']} "
              f"infer={run['infer_template_hash']}")

print("== accum-first-loss ==")
ea, ef = V("exploding-accum"), V("exploding-accum-fix")
print(f"scale=none  first {ea['first_loss']:.4f}  last {ea.get('last_loss')}")
print(f"scale=token first {ef['first_loss']:.4f}  last {ef.get('last_loss')}")
if ea['first_loss'] and ef['first_loss']:
    print(f"ratio none/token {ea['first_loss']/ef['first_loss']:.3f}  accum {ea['accum']}")
ceil = 1.15 * math.log(ea["vocab_size"])
print(f"monitor ceiling {ceil:.4f}  log(vocab) {math.log(ea['vocab_size']):.4f}")

print("== nan-step ==")
nb, nf = V("nan"), V("nan-fix")
print(f"broken first non-finite step {first_nonfinite(nb)}  hist_len {len(nb['hist'])}")
print(f"fix finite {nf.get('finite')}  first {nf['first_loss']}  last {nf.get('last_loss')}")

print("== spike-ratio ==")
sb, sf = V("loss-spike"), V("loss-spike-fix")
for name, run in ("broken", sb), ("fix (skip update)", sf):
    xs, ys = losses(run)
    # find the flagged step
    steps = [a["step"] for a in run.get("alerts") or [] if a["kind"] == "loss_spike"]
    step = steps[0] if steps else 8
    by = {int(h["step"]): h for h in run["hist"]}
    spiked = by.get(step, {})
    prev = by.get(step - 1, {})
    nxt = by.get(step + 1, {})
    print(f"{name}: step {step} loss {spiked.get('loss')}  "
          f"prev {prev.get('loss')}  next {nxt.get('loss')}  "
          f"skipped {bool(spiked.get('skipped'))}  "
          f"details {([a['details'] for a in run.get('alerts') or [] if a['kind']=='loss_spike'] or ['-'])[0]}")

print("== adapter-delta ==")
db, df = V("dead-adapter"), V("dead-adapter-fix")
for name, run in ("alpha=0", db), ("alpha=32", df):
    sc = run.get("score") or {}
    print(f"{name}: L2 delta {run.get('adapter_delta')}  "
          f"max|grad| {run.get('adapter_grad_max')}  "
          f"first {run.get('first_loss')}  last {run.get('last_loss')}  "
          f"format {sc.get('format')}  all {sc.get('all')}")

print("== leakage-overlap ==")
lb, lf = V("label-leakage"), V("label-leakage-fix")
print(f"broken overlap {lb.get('overlap_n')}  frac {lb.get('overlap_frac')}")
print(f"fix    overlap {lf.get('overlap_n')}  frac {lf.get('overlap_frac')}")
for name, run in ("leaky val=train[:16]", lb), ("honest val=test[:16]", lf):
    if run.get("val_curve"):
        last = run["val_curve"][-1]
        print(f"{name} last curve {last}")
    sc = run.get("score") or {}
    print(f"{name} infer format {sc.get('format')}  all {sc.get('all')}")

print("== checkpoint-resume ==")
ck = V("checkpoint-resume")
print(f"max abs loss diff {ck['max_abs_loss_diff']}  identical {ck['identical']}  "
      f"ckpt_step {ck['ckpt_step']}  steps {ck['steps']}")

print("== forgot-opt ==")
fo = V("forgot-opt")
print(f"max abs loss diff vs honest resume {fo['max_abs_loss_diff']}")

print("== spike-threshold ==")
st = V("spike-threshold")
print(f"factor 2.5 fired {st['tight']}  n {st['tight_n']}")
print(f"factor 10  fired {st['loose']}  n {st['loose_n']}")

print("== prompt-mask ==")
pm = V("prompt-mask")
print(f"mask=all first {pm.get('first_loss')}  last {pm.get('last_loss')}  "
      f"format {(pm.get('score') or {}).get('format')}  "
      f"all {(pm.get('score') or {}).get('all')}")
# Compare first loss to the completion-only healthy run.
h = V("healthy")
if pm.get("first_loss") and h.get("first_loss"):
    print(f"healthy (completion only) first {h['first_loss']:.4f}  last {h.get('last_loss')}")
    print(f"prompt-mask minus healthy, first step {pm['first_loss']-h['first_loss']:.4f}")


# ----- figures -----
def _xy(run):
    return losses(run)


def fig_six():
    """Six annotated pathological loss curves, each against the healthy run."""
    f, axes = plots.plt.subplots(2, 3, figsize=(7.2, 5.1))
    hx, hy = _xy(V("healthy"))
    panels = [
        ("template mismatch", V("template-mismatch"), "loss falls; the notes do not", "train loss"),
        ("exploding accumulation", V("exploding-accum"), "first step already too large", "logged loss"),
        ("non-finite loss", V("nan"), "the run dies at the first NaN", "train loss"),
        ("loss spike", V("loss-spike"), "one scrambled batch", "train loss"),
        ("dead adapter", V("dead-adapter"), "alpha = 0, the curve is flat", "train loss"),
        ("label leakage", V("label-leakage"), "the 'val' set is in the train set", "train loss"),
    ]
    for ax, (title, run, note, ylab) in zip(axes.ravel(), panels):
        ax.grid(True, color="0.85", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if title != "exploding accumulation":
            ax.plot(hx, hy, color=plots.PALETTE[2], ls="--", lw=1.2, marker="^",
                    ms=3, label="healthy")
        xs, ys = _xy(run)
        ax.plot(xs, ys, color=plots.PALETTE[0], ls="-", lw=1.4, marker="o",
                ms=3.5, label="broken")
        if title == "non-finite loss":
            step = first_nonfinite(run)
            if step is not None:
                y0 = ys[-1] if ys else 1.0
                ax.axvline(step, color=plots.PALETTE[3], ls=":", lw=1.2)
                ax.annotate(f"NaN at {step}", xy=(step, y0),
                            xytext=(0.55, 0.7), textcoords="axes fraction",
                            fontsize=7, color=plots.PALETTE[3],
                            arrowprops=dict(arrowstyle="->", color=plots.PALETTE[3], lw=0.8))
        if title == "loss spike" and xs:
            # annotate the peak
            i = int(np.argmax(ys))
            ax.annotate(f"step {xs[i]}", xy=(xs[i], ys[i]),
                        xytext=(0.55, 0.8), textcoords="axes fraction",
                        fontsize=7, color=plots.PALETTE[1],
                        arrowprops=dict(arrowstyle="->", color=plots.PALETTE[1], lw=0.8))
        if title == "exploding accumulation":
            fx, fy = _xy(V("exploding-accum-fix"))
            ax.plot(fx, fy, color=plots.PALETTE[2], ls="--", lw=1.2, marker="^",
                    ms=3, label="token-weighted")
            ax.annotate("logged sum", xy=(xs[0], ys[0]) if xs else (1, 1),
                        xytext=(0.4, 0.8), textcoords="axes fraction",
                        fontsize=7, color=plots.PALETTE[0],
                        arrowprops=dict(arrowstyle="->", color=plots.PALETTE[0], lw=0.8))
        ax.set_title(title, fontsize=9, color="#1b4f8c")
        ax.set_xlabel("step", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6, frameon=False, loc="best")
        # quiet caption in the corner
        ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=6,
                color="0.25", va="bottom")
    f.tight_layout()
    plots.save(f, 21, "pathological_curves")


def fig_resume():
    f, ax = plots.fig(6.2, 3.6)
    ck = V("checkpoint-resume")
    xc, yc = [], []
    xr, yr = [], []
    for h in ck["continuous"]:
        if h.get("loss") is not None and math.isfinite(float(h["loss"])):
            xc.append(h["step"]); yc.append(h["loss"])
    for h in ck["resumed"]:
        if h.get("loss") is not None and math.isfinite(float(h["loss"])):
            xr.append(h["step"]); yr.append(h["loss"])
    ax.plot(xc, yc, color=plots.PALETTE[0], ls="-", lw=2.0, marker="o", ms=5, label="continuous")
    ax.plot(xr, yr, color=plots.PALETTE[1], ls="--", lw=1.4, marker="s", ms=4, label="resumed from step 8")
    ax.axvline(8, color=plots.PALETTE[3], ls=":", lw=1.2, label="checkpoint")
    ax.set_xlabel("step")
    ax.set_ylabel("train loss")
    ax.legend(frameon=False, fontsize=8)
    d = ck["max_abs_loss_diff"]
    ax.set_title(f"max abs. difference {d:.1e}" if d is not None else "resume comparison")
    plots.save(f, 21, "checkpoint_resume")


def fig_forgot():
    f, ax = plots.fig(6.2, 3.6)
    fo = V("forgot-opt")
    for hist, lab, i in (
        (fo["honest"], "honest resume (weights + Adam)", 0),
        (fo["forgot"], "weights only, fresh Adam moments", 1),
    ):
        xs = [h["step"] for h in hist if h.get("loss") is not None]
        ys = [h["loss"] for h in hist if h.get("loss") is not None]
        st = plots.STYLES[i]
        ax.plot(xs, ys, label=lab, lw=1.6, **st)
    ax.set_xlabel("step")
    ax.set_ylabel("train loss after step 8")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 21, "forgot_optimizer")


def fig_leak():
    f, ax = plots.fig(6.2, 3.8)
    lb, lf = V("label-leakage"), V("label-leakage-fix")
    # broken: train, leaky val, true val
    def series(curve, key):
        return [p["step"] for p in curve if p.get(key) is not None], \
               [p[key] for p in curve if p.get(key) is not None]
    for run, key, lab, i in (
        (lb, "train", "train (leaky run)", 0),
        (lb, "val", "val = train slice", 1),
        (lb, "true_val", "true held-out, same run", 3),
        (lf, "val", "honest val = test slice", 2),
    ):
        xs, ys = series(run.get("val_curve") or [], key)
        if xs:
            st = plots.STYLES[i % len(plots.STYLES)]
            ax.plot(xs, ys, label=lab, lw=1.6, **st)
    ax.set_xlabel("step")
    ax.set_ylabel("token loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 21, "train_vs_val_leak")


def fig_template():
    f, ax = plots.fig(6.0, 3.6)
    tm, tf = V("template-mismatch"), V("template-mismatch-fix")
    labs = ["Alpaca infer", "same weights,\ntrain template", "fix: train\ntemplate at infer"]
    scores = [tm.get("score") or {}, tm.get("score_train_tmpl") or {}, tf.get("score") or {}]
    fmt = [s.get("format", 0) for s in scores]
    alls = [s.get("all", 0) for s in scores]
    x = np.arange(len(labs))
    w = 0.36
    ax.bar(x - w/2, fmt, w, label="format valid", color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.bar(x + w/2, alls, w, label="all four fields", color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("share of 16 held-out notes")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 21, "template_format")


def fig_adapter():
    f, ax = plots.fig(6.0, 3.6)
    db, df = V("dead-adapter"), V("dead-adapter-fix")
    for run, lab, i in ((db, "alpha = 0", 1), (df, "alpha = 32", 0)):
        xs, ys = _xy(run)
        st = plots.STYLES[i]
        ax.plot(xs, ys, label=f"{lab}, L2 delta {run.get('adapter_delta'):.2e}", lw=1.6, **st)
    ax.set_xlabel("step")
    ax.set_ylabel("train loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 21, "dead_adapter")


def fig_spike():
    f, ax = plots.fig(6.2, 3.6)
    for run, lab, i in (
        (V("loss-spike"), "update applied", 1),
        (V("loss-spike-fix"), "update skipped", 0),
    ):
        xs, ys = _xy(run)
        st = plots.STYLES[i]
        ax.plot(xs, ys, label=lab, lw=1.6, **st)
    ax.axvline(8, color=plots.PALETTE[3], ls=":", lw=1.2, label="scrambled batch")
    ax.set_xlabel("step")
    ax.set_ylabel("train loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 21, "loss_spike")


def fig_alerts():
    f, ax = plots.fig(7.0, 4.2)
    runs = [
        "healthy", "template-mismatch", "template-mismatch-fix",
        "exploding-accum", "exploding-accum-fix", "nan", "nan-fix",
        "loss-spike", "loss-spike-fix", "dead-adapter", "dead-adapter-fix",
        "label-leakage", "label-leakage-fix",
    ]
    kinds = ["template_mismatch", "exploding_accum", "nan", "loss_spike",
             "dead_adapter", "label_leakage"]
    M = np.zeros((len(kinds), len(runs)))
    for j, k in enumerate(runs):
        fired = set(alerts_of(k))
        for i, kind in enumerate(kinds):
            M[i, j] = 1.0 if kind in fired else 0.0
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([r.replace("-", "\n") for r in runs], fontsize=6)
    ax.set_yticks(range(len(kinds)))
    ax.set_yticklabels([k.replace("_", " ") for k in kinds], fontsize=8)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, "yes", ha="center", va="center", fontsize=6, color="#1b4f8c")
    plots.save(f, 21, "monitor_alerts")


fig_six()
fig_resume()
fig_forgot()
fig_leak()
fig_template()
fig_adapter()
fig_spike()
fig_alerts()
print("wrote figures/ch21/*.png")

# ----- scoreboard -----
sb = Scoreboard()
ck = V("checkpoint-resume")
sb.record(21, "resume_max_abs_loss_diff", ck["max_abs_loss_diff"] or 0.0, "",
          "16-step Scribe run, snapshot at step 8, resumed to 16, fp32 CPU")
sb.record(21, "exploding_accum_first_loss", V("exploding-accum")["first_loss"], "",
          "scale=none, micro-batch 1, accum 8, first logged loss")
sb.record(21, "exploding_accum_fixed_first_loss", V("exploding-accum-fix")["first_loss"], "",
          "same window, token-weighted loss")
step = first_nonfinite(V("nan"))
if step is not None:
    sb.record(21, "nan_first_nonfinite_step", step, "steps",
              "fp16, no GradScaler, first non-finite train loss")
db, df = V("dead-adapter"), V("dead-adapter-fix")
sb.record(21, "dead_adapter_l2_delta", db.get("adapter_delta"), "",
          "LoRA r=16, lora_alpha=0, L2 change of adapter weights after 16 steps")
sb.record(21, "live_adapter_l2_delta", df.get("adapter_delta"), "",
          "same recipe, lora_alpha=32")
tm = V("template-mismatch")
sb.record(21, "template_mismatch_format", (tm.get("score") or {}).get("format", 0),
          "fraction", "trained with kiln template, generated with Alpaca template, 16 notes")
sb.record(21, "template_match_format",
          (tm.get("score_train_tmpl") or {}).get("format", 0), "fraction",
          "same weights and 16 notes, generated with the training template")
sb.record(21, "leaky_val_overlap_frac", V("label-leakage").get("overlap_frac"),
          "fraction", "held-out split taken as TRAIN[:16]")
fo = V("forgot-opt")
sb.record(21, "forgot_opt_max_abs_loss_diff", fo["max_abs_loss_diff"], "",
          "resume from step 8 with fresh Adam moments vs honest resume")
print("scoreboard: chapter 21 rows recorded")
