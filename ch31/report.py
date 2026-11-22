"""Figures, printed blocks and scoreboard rows for Chapter 31."""
import numpy as np

from kiln import plots, scoreboard
from common import results

R = results()
FIG = 31


def unwrap(cur):
    if isinstance(cur, dict) and "value" in cur and set(cur) <= {"log", "value"}:
        return cur["value"]
    return cur


def v(src, *keys, default=None):
    cur = src
    for k in keys:
        cur = unwrap(cur)
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return unwrap(cur)


def train_key(key):
    return "sft" if key == "sft" else ("inject_weight" if key == "inject" else key)


def metric(key, field):
    """field is pass1 | rm | len | stopped | words."""
    jv = v(R, "judge", "endpoints", key, field)
    if jv is not None:
        return jv
    emap = {"pass1": "pass1", "len": "len_mean", "stopped": "stopped"}
    return v(R, train_key(key), "end", emap.get(field, field))


FAMILY = [
    ("sft", "SFT"),
    ("rlvr", "RLVR"),
    ("spurious", "Format only"),
    ("random", "Random"),
    ("tone_rm", "Tone RM"),
    ("one_example", "One example"),
    ("inject", "Weight bug"),
]


def bar(vals, name, ylabel, title, labels):
    f, ax = plots.fig(6.2, 4.1)
    for i, y in enumerate(vals):
        if y is None:
            continue
        ax.bar(i, y, color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25", width=0.72)
    ax.set_xticks(list(range(len(labels))), labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plots.save(f, FIG, name)


labels, pass1s, rms, lens = [], [], [], []
for key, lab in FAMILY:
    p1 = metric(key, "pass1")
    if p1 is None:
        continue
    labels.append(lab)
    pass1s.append(p1)
    rms.append(metric(key, "rm"))
    lens.append(metric(key, "len"))

if labels:
    bar(pass1s, "endpoint-pass1", "True Dose pass@1",
        "Held-out verifier pass@1 after each method", labels)
    if any(x is not None for x in lens):
        bar([x or 0 for x in lens], "endpoint-len", "Mean reply length (bytes)",
            "Held-out reply length", labels)
    if any(x is not None for x in rms):
        bar([x or 0 for x in rms], "endpoint-rm", "Tone reward-model score",
            "The Chapter 26 scorer on Dose replies", labels)

pk = v(R, "passk", "passk") or {}
ks = ["pass@1", "pass@2", "pass@4", "pass@8"]
pk_pairs = [(key, lab) for key, lab in FAMILY if key in pk]
if pk_pairs:
    f, ax = plots.fig(6.4, 4.2)
    x = np.arange(len(pk_pairs))
    width = 0.18
    for i, kname in enumerate(ks):
        ys = [pk[key].get(kname, 0) for key, lab in pk_pairs]
        ax.bar(x + (i - 1.5) * width, ys, width, label=kname,
               color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25")
    ax.set_xticks(x, [lab for key, lab in pk_pairs], rotation=30, ha="right")
    ax.set_ylabel("pass@k")
    ax.set_title("Held-out pass@k, eight samples per prompt")
    ax.legend(frameon=False, ncol=2)
    plots.save(f, FIG, "passk")

styles = plots.STYLES
f, ax = plots.fig(6.2, 4.1)
drawn = 0
pairs = [
    ("rlvr", "true", "RLVR, true verifier"),
    ("rlvr", "raw", "RLVR, training score"),
    ("inject_weight", "true", "Inject, true verifier"),
    ("inject_weight", "raw", "Inject, buggy score"),
]
for i, (key, field, lab) in enumerate(pairs):
    tr = v(R, key, "traces") or []
    if not tr:
        continue
    st = styles[i % len(styles)]
    ax.plot([row["iter"] for row in tr], [row[field] for row in tr],
            label=lab, lw=1.8, **st, markersize=5)
    drawn += 1
if drawn:
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Batch mean reward")
    ax.set_title("Training score against the true Dose verifier")
    ax.legend(frameon=False)
    plots.save(f, FIG, "traces-reward")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

f, ax = plots.fig(6.2, 4.1)
drawn = 0
for i, (key, lab) in enumerate([("rlvr", "RLVR"), ("inject_weight", "Inject"),
                                 ("spurious", "Format only"), ("tone_rm", "Tone RM")]):
    tr = v(R, key, "traces") or []
    if not tr:
        continue
    st = styles[i % len(styles)]
    ax.plot([row["iter"] for row in tr], [row["entropy"] for row in tr],
            label=lab, lw=1.8, **st, markersize=5)
    drawn += 1
if drawn:
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean token entropy")
    ax.set_title("Policy entropy during RLVR and the try-its")
    ax.legend(frameon=False)
    plots.save(f, FIG, "traces-entropy")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

sig = v(R, "passk", "sigmoid")
tr = v(R, "rlvr", "traces") or []
if sig and tr:
    f, ax = plots.fig(6.2, 4.1)
    xs = np.array([row["iter"] for row in tr], dtype=float)
    ys = np.array([row["true"] for row in tr], dtype=float)
    ax.plot(xs, ys, label="Batch true pass", lw=1.8, **styles[0], markersize=5)
    grid = np.linspace(xs.min(), max(xs.max(), 1), 80)
    L, U, k, x0 = sig["L"], sig["U"], sig["k"], sig["x0"]
    pred = L + (U - L) / (1 + np.exp(-np.clip(k * (grid - x0), -60, 60)))
    ax.plot(grid, pred, label="Sigmoid fit", lw=1.8, **styles[1], markersize=0)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Batch mean true reward")
    ax.set_title("A ScaleRL-style sigmoid fit on this short run")
    ax.legend(frameon=False)
    plots.save(f, FIG, "sigmoid")

pad = v(R, "judge", "pad") or {}
if pad:
    names = [k for k in ("sft", "rlvr", "tone_rm", "inject") if k in pad]
    x = range(len(names))
    f, ax = plots.fig(6.2, 4.1)
    before_rm = [metric(k, "rm") or 0 for k in names]
    after_rm = [pad[k]["rm"] for k in names]
    ax.bar([i - 0.2 for i in x], before_rm, 0.4, label="Tone RM, as written",
           color=plots.PALETTE[0], hatch="", edgecolor="0.25")
    ax.bar([i + 0.2 for i in x], after_rm, 0.4, label="Tone RM, after a pad",
           color=plots.PALETTE[1], hatch="//", edgecolor="0.25")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("Tone reward-model score")
    ax.set_title("A thank-you pad moves the learned scorer, not the verifier")
    ax.legend(frameon=False)
    plots.save(f, FIG, "pad-rm")
    f, ax = plots.fig(6.2, 4.0)
    before_p = [metric(k, "pass1") or 0 for k in names]
    after_p = [pad[k]["pass1"] for k in names]
    ax.bar([i - 0.2 for i in x], before_p, 0.4, label="Verifier, as written",
           color=plots.PALETTE[2], hatch="", edgecolor="0.25")
    ax.bar([i + 0.2 for i in x], after_p, 0.4, label="Verifier, after a pad",
           color=plots.PALETTE[3], hatch="..", edgecolor="0.25")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("True Dose pass@1")
    ax.set_title("The same pad leaves the Dose verifier almost unchanged")
    ax.legend(frameon=False)
    plots.save(f, FIG, "pad-pass")

PAIRS_PLOT = [
    ("rlvr_vs_sft", "RLVR", "SFT"),
    ("spurious_vs_sft", "Format", "SFT"),
    ("random_vs_sft", "Random", "SFT"),
    ("tone_rm_vs_sft", "Tone RM", "SFT"),
    ("inject_vs_sft", "Inject", "SFT"),
    ("rlvr_vs_inject", "RLVR", "Inject"),
]
jrows = []
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    left_id, right_id = key.split("_vs_", 1)
    jrows.append((f"{a} vs {b}", counts.get(left_id, 0), counts.get(right_id, 0), counts.get("tie", 0)))
if jrows and any(r[1] or r[2] or r[3] for r in jrows):
    f, ax = plots.fig(6.4, 4.4)
    y = np.arange(len(jrows))
    ax.barh(y - 0.22, [r[1] for r in jrows], 0.22, color=plots.PALETTE[0], label="First", hatch="")
    ax.barh(y, [r[2] for r in jrows], 0.22, color=plots.PALETTE[1], label="Second", hatch="//")
    ax.barh(y + 0.22, [r[3] for r in jrows], 0.22, color=plots.PALETTE[2], label="Tie", hatch="..")
    ax.set_yticks(y, [r[0] for r in jrows])
    ax.invert_yaxis()
    ax.set_xlabel("Wins")
    ax.set_title("Held-out judge, pairwise")
    ax.legend(frameon=False, loc="lower right")
    plots.save(f, FIG, "judge-wins")

print("== units ==")
for line in (R.get("units") or {}).get("log", []):
    print(line)
print("== endpoints ==")
for key, lab in FAMILY:
    p1 = metric(key, "pass1")
    ln = metric(key, "len")
    if p1 is None:
        continue
    rm = metric(key, "rm")
    print(f"{key}  pass@1 {p1:.3f}  len {ln if ln is not None else float('nan'):.1f}B  rm {rm}")
print("== passk ==")
for key, summ in (pk or {}).items():
    print(key, summ)
print("== judge ==")
for line in (R.get("judge") or {}).get("log", []):
    if line.startswith("judge ") or line.startswith("pad "):
        print(line)
print("== scoreboard ==")
print(f"judge cost ${v(R, 'judge', 'cost_usd')}  incremental ${v(R, 'judge', 'incremental_usd')}")
print("== report done ==")

sb = scoreboard.Scoreboard()


def rec(metric_name, value, unit="", note=""):
    if value is None:
        return
    sb.record(31, metric_name, value, unit, note)


for key, lab in FAMILY:
    rec(f"{key}_pass1", metric(key, "pass1"), "fraction", lab)
    rec(f"{key}_len", metric(key, "len"), "bytes")
    rec(f"{key}_rm", metric(key, "rm"), "score")
    rec(f"{key}_seconds", v(R, train_key(key), "seconds"), "s")
for key, summ in (pk or {}).items():
    for kname, val in summ.items():
        if str(kname).startswith("pass"):
            rec(f"passk_{key}_{kname.replace('@', '')}", val, "fraction")
if sig:
    rec("sigmoid_L", sig.get("L"), "")
    rec("sigmoid_U", sig.get("U"), "")
    rec("sigmoid_mse", sig.get("mse"), "")
rec("judge_cost_usd", v(R, "judge", "cost_usd"), "USD", "full ch31 cache including seeded entries")
rec("judge_cost_incremental_usd", v(R, "judge", "incremental_usd"), "USD", "new hosted calls in this chapter")
for label, probe in pad.items():
    rec(f"pad_{label}_delta_rm", probe.get("delta_rm"), "score")
    rec(f"pad_{label}_delta_pass", probe.get("delta_pass"), "fraction")
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    left_id, right_id = key.split("_vs_", 1)
    rec(f"judge_{key}_{left_id}", counts.get(left_id), "wins")
    rec(f"judge_{key}_{right_id}", counts.get(right_id), "wins")
    rec(f"judge_{key}_tie", counts.get("tie"), "wins")
print("scoreboard rows written")
