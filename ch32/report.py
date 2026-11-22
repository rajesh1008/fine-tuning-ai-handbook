"""Figures, printed blocks and scoreboard rows for Chapter 32."""
import numpy as np

from kiln import plots, scoreboard
from common import results

R = results()
FIG = 32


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


def metric(key, field):
    jv = v(R, "judge", "endpoints", key, field)
    if jv is not None:
        return jv
    ev = v(R, "sft_bundle", key, "end", field)
    if ev is not None:
        return ev
    ev = v(R, key, "end", field)
    return ev


FAMILY = [
    ("ch31_sft", "Ch31 SFT"),
    ("ch31_rlvr", "Ch31 RLVR"),
    ("cot", "Gold CoT"),
    ("grok", "Grok CoT"),
    ("limo", "LIMO-32"),
    ("inject", "Dirty traces"),
    ("rl", "CoT + RLVR"),
    ("lenpen", "Length tax"),
    ("lenreward", "Length reward"),
]


def bar(vals, name, ylabel, title, labels):
    f, ax = plots.fig(6.4, 4.2)
    for i, y in enumerate(vals):
        if y is None:
            continue
        ax.bar(i, y, color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25", width=0.72)
    ax.set_xticks(list(range(len(labels))), labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plots.save(f, FIG, name)


labels, pass1s, procs, lens = [], [], [], []
for key, lab in FAMILY:
    p1 = metric(key, "pass1")
    if p1 is None:
        continue
    labels.append(lab)
    pass1s.append(p1)
    procs.append(metric(key, "process"))
    lens.append(metric(key, "len"))

if labels:
    bar(pass1s, "endpoint-pass1", "True Dose pass@1",
        "Held-out outcome pass@1 after each reasoning recipe", labels)
    if any(x is not None for x in procs):
        bar([x or 0 for x in procs], "endpoint-process", "Process pass@1",
            "Held-out working that matches the gold procedure", labels)
    if any(x is not None for x in lens):
        bar([x or 0 for x in lens], "endpoint-len", "Mean reply length (bytes)",
            "Held-out reply length, working included", labels)

# pass@k from budget
pk = {}
for key, lab in FAMILY:
    row = v(R, "budget", key, "passk") or {}
    if row:
        pk[key] = row
if pk:
    f, ax = plots.fig(6.4, 4.2)
    ks = ["pass@1", "pass@2", "pass@4", "pass@8"]
    pairs = [(k, lab) for k, lab in FAMILY if k in pk]
    x = np.arange(len(pairs))
    width = 0.18
    for i, kname in enumerate(ks):
        ys = [pk[k].get(kname, 0) for k, lab in pairs]
        ax.bar(x + (i - 1.5) * width, ys, width, label=kname,
               color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25")
    ax.set_xticks(x, [lab for k, lab in pairs], rotation=30, ha="right")
    ax.set_ylabel("pass@k")
    ax.set_title("Held-out pass@k, eight samples, budget 160 bytes")
    ax.legend(frameon=False, ncol=2)
    plots.save(f, FIG, "passk")

# budget curves: accuracy vs max tokens
styles = plots.STYLES
f, ax = plots.fig(6.4, 4.2)
drawn = 0
curve_keys = [("cot", "Gold CoT"), ("ch31_sft", "Ch31 SFT"),
              ("inject", "Dirty traces"), ("rl", "CoT + RLVR"), ("limo", "LIMO-32")]
for i, (key, lab) in enumerate(curve_keys):
    curves = v(R, "budget", key, "curves") or {}
    if not curves:
        continue
    xs, ys = [], []
    for b in sorted(curves, key=lambda s: int(s)):
        xs.append(int(b))
        ys.append(curves[b]["plain"]["pass1"])
    st = styles[i % len(styles)]
    ax.plot(xs, ys, label=lab, lw=1.8, **st, markersize=5)
    drawn += 1
if drawn:
    ax.set_xlabel("Maximum new bytes")
    ax.set_ylabel("Greedy pass@1")
    ax.set_title("Outcome accuracy against a thinking budget")
    ax.legend(frameon=False)
    plots.save(f, FIG, "budget-plain")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

f, ax = plots.fig(6.4, 4.2)
drawn = 0
for i, (key, lab) in enumerate(curve_keys):
    curves = v(R, "budget", key, "curves") or {}
    if not curves:
        continue
    xs, yp, yf = [], [], []
    for b in sorted(curves, key=lambda s: int(s)):
        xs.append(int(b))
        yp.append(curves[b]["plain"]["pass1"])
        yf.append(curves[b]["forced"]["pass1"])
    st = styles[i % len(styles)]
    ax.plot(xs, yp, label=f"{lab}, greedy", lw=1.6, **st, markersize=5)
    st2 = dict(styles[(i + 3) % len(styles)])
    ax.plot(xs, yf, label=f"{lab}, Wait", lw=1.6, **st2, markersize=5)
    drawn += 1
    if i >= 2:
        break  # keep the forced plot readable: first three methods
if drawn:
    ax.set_xlabel("Maximum new bytes")
    ax.set_ylabel("Greedy pass@1")
    ax.set_title("s1-style Wait forcing against the same budget")
    ax.legend(frameon=False, ncol=2)
    plots.save(f, FIG, "budget-forced")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

# RL traces
f, ax = plots.fig(6.2, 4.1)
drawn = 0
for i, (key, field, lab) in enumerate([
    ("rl", "true", "RLVR, true verifier"),
    ("rl", "process", "RLVR, process"),
    ("lenpen", "true", "Length tax, true"),
    ("lenreward", "true", "Length reward, true"),
    ("lenreward", "raw", "Length reward, training score"),
]):
    tr = v(R, key, "traces") or []
    if not tr:
        continue
    st = styles[i % len(styles)]
    ax.plot([row["iter"] for row in tr], [row[field] for row in tr],
            label=lab, lw=1.8, **st, markersize=5)
    drawn += 1
if drawn:
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Batch mean")
    ax.set_title("RLVR on a CoT start, including a length-only reward")
    ax.legend(frameon=False)
    plots.save(f, FIG, "traces-reward")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

f, ax = plots.fig(6.2, 4.1)
drawn = 0
for i, (key, lab) in enumerate([("rl", "CoT + RLVR"), ("lenpen", "Length tax"),
                                 ("lenreward", "Length reward")]):
    tr = v(R, key, "traces") or []
    if not tr:
        continue
    st = styles[i % len(styles)]
    ax.plot([row["iter"] for row in tr], [row["len"] for row in tr],
            label=lab, lw=1.8, **st, markersize=5)
    drawn += 1
if drawn:
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean sampled length (bytes)")
    ax.set_title("Reply length during the three RL runs")
    ax.legend(frameon=False)
    plots.save(f, FIG, "traces-len")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

# judge wins
PAIRS_PLOT = [
    ("cot_vs_ch31_sft", "CoT", "Ch31 SFT"),
    ("grok_vs_cot", "Grok CoT", "Gold CoT"),
    ("limo_vs_cot", "LIMO-32", "Gold CoT"),
    ("rl_vs_cot", "RLVR", "Gold CoT"),
    ("lenpen_vs_rl", "Length tax", "RLVR"),
    ("inject_vs_cot", "Dirty", "Gold CoT"),
    ("lenreward_vs_cot", "Length reward", "Gold CoT"),
]
jrows = []
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    left_id, right_id = key.split("_vs_", 1)
    jrows.append((f"{a} vs {b}", counts.get(left_id, 0), counts.get(right_id, 0), counts.get("tie", 0)))
if jrows and any(r[1] or r[2] or r[3] for r in jrows):
    f, ax = plots.fig(6.4, 4.6)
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

# pad
pad = v(R, "judge", "pad") or {}
if pad:
    names = [k for k in ("ch31_sft", "cot", "inject", "rl") if k in pad]
    x = range(len(names))
    f, ax = plots.fig(6.2, 4.0)
    before = [metric(k, "pass1") or 0 for k in names]
    after = [pad[k]["pass1"] for k in names]
    ax.bar([i - 0.2 for i in x], before, 0.4, label="Verifier, as written",
           color=plots.PALETTE[2], hatch="", edgecolor="0.25")
    ax.bar([i + 0.2 for i in x], after, 0.4, label="Verifier, after a pad",
           color=plots.PALETTE[3], hatch="..", edgecolor="0.25")
    ax.set_xticks(list(x), names)
    ax.set_ylabel("True Dose pass@1")
    ax.set_title("A thank-you pad still leaves the Dose verifier unchanged")
    ax.legend(frameon=False)
    plots.save(f, FIG, "pad-pass")

print("== units ==")
for line in (R.get("units") or {}).get("log", []):
    print(line)
print("== teacher ==")
print("train", v(R, "teacher", "train", "summary"))
print("test", v(R, "teacher", "test", "summary"))
print("cost", v(R, "teacher", "cost_usd"), "incremental", v(R, "teacher", "incremental_usd"))
print("== endpoints ==")
for key, lab in FAMILY:
    p1 = metric(key, "pass1")
    if p1 is None:
        continue
    print(f"{key}  pass@1 {p1:.3f}  process {metric(key, 'process')}  "
          f"len {metric(key, 'len')}  work {metric(key, 'has_work')}")
print("== judge ==")
for line in (R.get("judge") or {}).get("log", []):
    if line.startswith("judge ") or line.startswith("pad "):
        print(line)
print("== scoreboard ==")
print(f"judge cost ${v(R, 'judge', 'cost_usd')}  incremental ${v(R, 'judge', 'incremental_usd')}")
print(f"teacher incremental ${v(R, 'teacher', 'incremental_usd')}")
print("== report done ==")

sb = scoreboard.Scoreboard()


def rec(metric_name, value, unit="", note=""):
    if value is None:
        return
    sb.record(32, metric_name, value, unit, note)


for key, lab in FAMILY:
    rec(f"{key}_pass1", metric(key, "pass1"), "fraction", lab)
    rec(f"{key}_process", metric(key, "process"), "fraction")
    rec(f"{key}_len", metric(key, "len"), "bytes")
    rec(f"{key}_has_work", metric(key, "has_work"), "fraction")
    rec(f"{key}_seconds", v(R, "sft_bundle", key, "seconds") or v(R, key, "seconds"), "s")
for key, summ in pk.items():
    for kname, val in summ.items():
        if str(kname).startswith("pass") or str(kname).startswith("process"):
            rec(f"passk_{key}_{kname.replace('@', '')}", val, "fraction")
rec("teacher_train_outcome", v(R, "teacher", "train", "summary", "outcome"), "fraction")
rec("teacher_train_process", v(R, "teacher", "train", "summary", "process"), "fraction")
rec("teacher_test_outcome", v(R, "teacher", "test", "summary", "outcome"), "fraction")
rec("teacher_test_process", v(R, "teacher", "test", "summary", "process"), "fraction")
rec("teacher_incremental_usd", v(R, "teacher", "incremental_usd"), "USD")
rec("judge_cost_usd", v(R, "judge", "cost_usd"), "USD", "full ch32 cache including seeded and teacher entries")
rec("judge_cost_incremental_usd", v(R, "judge", "incremental_usd"), "USD", "new hosted calls in the judge step")
for label, probe in pad.items():
    rec(f"pad_{label}_delta_pass", probe.get("delta_pass"), "fraction")
    rec(f"pad_{label}_delta_process", probe.get("delta_process"), "fraction")
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    left_id, right_id = key.split("_vs_", 1)
    rec(f"judge_{key}_{left_id}", counts.get(left_id), "wins")
    rec(f"judge_{key}_{right_id}", counts.get(right_id), "wins")
    rec(f"judge_{key}_tie", counts.get("tie"), "wins")
print("scoreboard rows written")
