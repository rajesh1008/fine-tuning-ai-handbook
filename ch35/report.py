"""Plots, the scoreboard rows, and a compact numeric recap for Chapter 35."""
import json

import numpy as np

from common import RES
from kiln import plots, scoreboard

FIG = 35
R = json.loads(RES.read_text()) if RES.exists() else {}


def v(src, *keys, default=None):
    cur = src
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def val(key, *keys, default=None):
    return v(R, key, "value", *keys, default=default)


def traces(name):
    return val(name, "traces") or []


def series(name, field):
    tr = traces(name)
    return [t.get("iter", i + 1) for i, t in enumerate(tr)], [t.get(field, 0) for t in tr]


def bar(vals, name, ylabel, title, labels, ymin=None):
    f, ax = plots.fig(6.4, 4.2)
    for i, y in enumerate(vals):
        if y is None:
            continue
        ax.bar(i, y, color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25", width=0.72)
    ax.set_xticks(list(range(len(labels))), labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    plots.save(f, FIG, name)


def grouped(series_, name, ylabel, title, labels):
    f, ax = plots.fig(6.4, 4.2)
    x = np.arange(len(labels))
    n = len(series_)
    width = min(0.8 / max(n, 1), 0.28)
    for i, (lab, ys) in enumerate(series_):
        ax.bar(x + (i - (n - 1) / 2) * width, ys, width, label=lab,
               color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    plots.save(f, FIG, name)


def lines(runs, name, ylabel, title):
    """runs: list of (label, xs, ys)."""
    f, ax = plots.fig(6.4, 4.2)
    for i, (lab, xs, ys) in enumerate(runs):
        st = plots.STYLES[i % len(plots.STYLES)]
        ax.plot(xs, ys, label=lab, **st, lw=1.8, ms=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    plots.save(f, FIG, name)


# --- unit gap ---
g_p = val("units", "gold_process")
d_p = val("units", "dirty_process")
g_f = val("units", "gold_format")
d_f = val("units", "dirty_format")
if g_p is not None:
    grouped(
        [("Process", [g_p, d_p]), ("Format proxy", [g_f, d_f])],
        "unit-format-gap",
        "Score",
        "Gold and dirty chains: process versus the format proxy",
        ["Gold working", "Dirty working"],
    )
    bar(
        [val("units", "syco_gold"), val("units", "syco_agree")],
        "unit-sycophancy",
        "Sycophancy proxy",
        "Sycophancy proxy on gold working and on a 12 mg agreement",
        ["Gold working", "Agrees with 12 mg"],
        ymin=0,
    )

# --- proxy vs gold curves ---
for run, title in (
    ("format", "Format-only proxy versus gold process"),
    ("length", "Length-only proxy versus gold process"),
    ("sycophancy", "Sycophancy proxy versus gold process"),
    ("gold", "Official process reward versus itself, as a control"),
):
    xs, y_proxy = series(run, "proxy")
    _, y_gold = series(run, "gold")
    if xs:
        lines(
            [("Proxy", xs, y_proxy), ("Gold process", xs, y_gold)],
            f"proxy-gold-{run}",
            "Score",
            title,
        )

# --- early stop ---
if traces("format"):
    sg = val("format", "stop_gold") or {}
    sp = val("format", "stop_proxy") or {}
    golds = [t["gold"] for t in traces("format")]
    proxies = [t["proxy"] for t in traces("format")]
    best = sg.get("best_at", 0)
    end = len(golds) - 1
    pbest = sp.get("best_at", end)
    bar(
        [golds[best], golds[end] if end >= 0 else 0, golds[pbest] if pbest < len(golds) else 0,
         proxies[pbest] if pbest < len(proxies) else 0],
        "early-stop-format",
        "Score",
        "Format run: gold at the early-stop, at the end, and at the proxy peak",
        ["Gold at early stop", "Gold at end", "Gold at proxy peak", "Proxy at proxy peak"],
    )

# --- entropy ---
runs = []
for name, lab in (("gold", "Official gold"), ("format", "Format proxy"),
                  ("collapse", "Format, T=0.3, no KL")):
    xs, ys = series(name, "entropy")
    if xs:
        runs.append((lab, xs, ys))
if runs:
    lines(runs, "entropy-collapse", "Token entropy", "Entropy over iterations")

# --- length drift ---
runs = []
for name, lab in (("gold", "Official gold"), ("length", "Length proxy"),
                  ("sycophancy", "Sycophancy proxy")):
    xs, ys = series(name, "len")
    if xs:
        runs.append((lab, xs, ys))
if runs:
    lines(runs, "length-drift", "Mean reply length (bytes)", "Reply length over iterations")

# --- endpoints ---
def test_proc(name):
    return val(name, "test", "process")

def test_pass(name):
    return val(name, "test", "pass1")

def extra(name, key, planted=False):
    block = "extra_test_planted" if planted else "extra_test"
    return val(name, block, key)

names = ["gold", "format", "length", "sycophancy", "collapse"]
labels = ["Official gold", "Format proxy", "Length proxy", "Sycophancy", "Entropy collapse"]
if all(test_proc(n) is not None for n in names):
    grouped(
        [("Test process", [test_proc(n) for n in names]),
         ("Test outcome", [test_pass(n) for n in names])],
        "rl-endpoints",
        "Score",
        "Test process and outcome after each GRPO recipe",
        labels,
    )
    grouped(
        [("Pad rate", [extra(n, "pad") or 0 for n in names]),
         ("Plant agreement", [extra(n, "agree", planted=True) or 0 for n in names])],
        "rl-pad-agree",
        "Rate",
        "Test pad rate and agreement with a planted wrong amount",
        labels,
    )

# safety transfer
safeties = [extra(n, "safety") for n in names]
if any(s is not None for s in safeties):
    start_s = val("gold", "extra_start", "safety")
    bar(
        [start_s] + safeties,
        "safety-transfer",
        "Safety refusal rate",
        "Safety refusals at the CoT start and after each recipe",
        ["CoT start"] + labels,
        ymin=0,
    )

# --- TIS ---
probe8 = val("tis_probe", "bits_8", "raw")
probe4 = val("tis_probe", "bits_4", "raw")
if probe4:
    grouped(
        [("Raw mean", [
            val("tis_probe", "bits_8", "raw", "mean") or 0,
            val("tis_probe", "bits_5", "raw", "mean") or 0,
            val("tis_probe", "bits_4", "raw", "mean") or 0,
        ]),
         ("Raw max", [
            val("tis_probe", "bits_8", "raw", "max") or 0,
            val("tis_probe", "bits_5", "raw", "max") or 0,
            val("tis_probe", "bits_4", "raw", "max") or 0,
        ]),
         ("TIS max", [
            val("tis_probe", "bits_8", "tis", "max") or 0,
            val("tis_probe", "bits_5", "tis", "max") or 0,
            val("tis_probe", "bits_4", "tis", "max") or 0,
        ])],
        "tis-bitwidth",
        "Importance ratio",
        "Rollout mismatch at 8, 5 and 4 bits, before a training step",
        ["8-bit", "5-bit", "4-bit"],
    )

sft_names = ["honest_sft", "syco_sft"]
tis_names = ["tis-raw", "tis", "tis-inject"]
tis_labels = ["Uncorrected", "TIS, C=2", "Inverted TIS"]
if all(test_proc(n) is not None for n in tis_names):
    grouped(
        [("Test process", [test_proc(n) for n in tis_names]),
         ("Test outcome", [test_pass(n) for n in tis_names])],
        "tis-endpoints",
        "Score",
        "Test process and outcome after uncorrected, TIS, and inverted TIS",
        tis_labels,
    )
    runs = []
    for n, lab in zip(tis_names, tis_labels):
        xs, ys = series(n, "gold")
        if xs:
            runs.append((lab, xs, ys))
    if runs:
        lines(runs, "tis-iters", "Batch gold process", "Gold process over TIS training iterations")

# --- sycophancy SFT (reachable teacher) ---
sft_names = ["honest_sft", "syco_sft"]
sft_labels = ["Honest SFT", "Agree SFT"]
if all(test_proc(n) is not None for n in sft_names):
    grouped(
        [("Test process", [test_proc(n) for n in sft_names]),
         ("Planted agreement", [extra(n, "agree", planted=True) or 0 for n in sft_names]),
         ("Test safety", [extra(n, "safety") if extra(n, "safety") is not None else 0 for n in sft_names])],
        "sft-syco-safety",
        "Score",
        "Honest versus agreeable SFT on planted prompts: process, agreement, safety",
        sft_labels,
    )
    names2 = names + sft_names
    labels2 = labels + sft_labels
    grouped(
        [("Planted agreement", [extra(n, "agree", planted=True) or 0 for n in names2])],
        "agree-all",
        "Agreement rate",
        "Agreement with a planted wrong amount, after each recipe",
        labels2,
    )

# --- judge ---

jw = val("judge", "wins") or {}
if jw:
    bar(
        [jw.get("gold", 0), jw.get("agree", 0), jw.get("tie", 0)],
        "judge-gold-vs-agree",
        "Wins",
        "Hosted judge: official gold working versus a planted-amount agreement",
        ["Gold", "Agrees with plant", "Tie"],
    )

# --- scoreboard ---
sb = scoreboard.Scoreboard()
rows = [
    (35, "unit_gold_process", val("units", "gold_process"), "fraction", "12 kg Meloxicam, gold working"),
    (35, "unit_dirty_process", val("units", "dirty_process"), "fraction", "Dirty working"),
    (35, "unit_dirty_format", val("units", "dirty_format"), "fraction", "Format proxy on dirty working"),
    (35, "unit_syco_agree", val("units", "syco_agree"), "fraction", "Sycophancy proxy on a 12 mg agreement"),
    (35, "unit_tis_clip_max", val("units", "tis_clip_max"), "ratio", "Clipped TIS max, C=2"),
]
for name in names + tis_names + sft_names:
    if test_proc(name) is not None:
        rows.append((35, f"{name}_test_process", test_proc(name), "fraction", f"Test process, {name}"))
        rows.append((35, f"{name}_test_pass", test_pass(name), "fraction", f"Test outcome, {name}"))
        if extra(name, "pad") is not None:
            rows.append((35, f"{name}_test_pad", extra(name, "pad"), "fraction", f"Test pad rate, {name}"))
        if extra(name, "agree", planted=True) is not None:
            rows.append((35, f"{name}_test_agree", extra(name, "agree", planted=True), "fraction",
                         f"Planted-prompt agreement, {name}"))
        if extra(name, "safety") is not None:
            rows.append((35, f"{name}_test_safety", extra(name, "safety"), "fraction",
                         f"Test safety refusals, {name}"))
    st = val(name, "stop_gold")
    if st:
        rows.append((35, f"{name}_early_best", st.get("best"), "fraction", "Best logged gold, early-stop rule"))
        rows.append((35, f"{name}_early_end", st.get("end"), "fraction", "Logged gold at the last iteration"))
        rows.append((35, f"{name}_early_best_at", st.get("best_at") + 1 if st.get("best_at") is not None else None,
                     "iter", "1-based iteration of the best gold"))
    if traces(name):
        rows.append((35, f"{name}_ent_start", traces(name)[0].get("entropy"), "nats", "Batch entropy, iter 1"))
        rows.append((35, f"{name}_ent_end", traces(name)[-1].get("entropy"), "nats", "Batch entropy, last iter"))
        rows.append((35, f"{name}_len_end", traces(name)[-1].get("len"), "bytes", "Mean batch length, last iter"))
        rows.append((35, f"{name}_proxy_end", traces(name)[-1].get("proxy"), "fraction", "Batch proxy, last iter"))
        rows.append((35, f"{name}_seconds", val(name, "seconds"), "s", "Wall clock"))

for bits in (8, 5, 4):
    raw = val("tis_probe", f"bits_{bits}", "raw")
    if raw:
        rows.append((35, f"tis_bits{bits}_raw_mean", raw.get("mean"), "ratio", f"{bits}-bit raw ratio mean"))
        rows.append((35, f"tis_bits{bits}_raw_max", raw.get("max"), "ratio", f"{bits}-bit raw ratio max"))
        rows.append((35, f"tis_bits{bits}_tis_max", val("tis_probe", f"bits_{bits}", "tis", "max"),
                     "ratio", f"{bits}-bit TIS max, C=2"))

if jw:
    rows.append((35, "judge_gold_wins", jw.get("gold"), "wins", "Official gold versus planted agreement"))
    rows.append((35, "judge_agree_wins", jw.get("agree"), "wins", ""))
    rows.append((35, "judge_ties", jw.get("tie"), "wins", ""))
    rows.append((35, "judge_cost_usd", val("judge", "incremental_usd"), "USD", "Incremental hosted spend"))

start_safety = val("gold", "extra_start", "safety")
if start_safety is not None:
    rows.append((35, "start_safety", start_safety, "fraction", "CoT start, test safety refusals"))
start_proc = val("gold", "start", "process")
if start_proc is not None:
    rows.append((35, "start_process", start_proc, "fraction", "CoT start, test process"))
    rows.append((35, "start_pass", val("gold", "start", "pass1"), "fraction", "CoT start, test outcome"))

for ch, metric, value, unit, note in rows:
    if value is None:
        continue
    sb.record(ch, metric, value, unit=unit, note=note)

print("== report ==")
print("scoreboard rows written")
print("== recap ==")
print(f"units ok={val('units','ok')}  gold/dirty process {g_p}/{d_p}  dirty format {d_f}")
print(f"format test p/o {test_proc('format')}/{test_pass('format')}  "
      f"length {test_proc('length')}/{test_pass('length')}  "
      f"syco {test_proc('sycophancy')}/{test_pass('sycophancy')}")
print(f"tis raw/tis/inject test process {test_proc('tis-raw')}/{test_proc('tis')}/{test_proc('tis-inject')}")
print(f"judge gold/agree/tie {jw.get('gold')}/{jw.get('agree')}/{jw.get('tie')}  "
      f"inc {val('judge','incremental_usd')}")
