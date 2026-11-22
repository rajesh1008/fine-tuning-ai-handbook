"""Plots, the scoreboard rows, and a compact numeric recap for Chapter 34."""
import json

import numpy as np

from common import RES
from kiln import plots, scoreboard

FIG = 34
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


def grouped(series, name, ylabel, title, labels):
    f, ax = plots.fig(6.4, 4.2)
    x = np.arange(len(labels))
    n = len(series)
    width = min(0.8 / max(n, 1), 0.28)
    for i, (lab, ys) in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * width, ys, width, label=lab,
               color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    plots.save(f, FIG, name)


def lines(series, name, ylabel, title, xs, xlabel="Generation"):
    """series: list of (legend, values) aligned with xs."""
    f, ax = plots.fig(6.4, 4.2)
    for i, (lab, ys) in enumerate(series):
        st = plots.STYLES[i % len(plots.STYLES)]
        ax.plot(xs, ys, label=lab, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(xs)
    ax.legend(frameon=False)
    plots.save(f, FIG, name)


# --- Units: gold vs dirty, official vs adversarial revisers, filters ---
gold_o, gold_p = val("units", "gold_outcome"), val("units", "gold_process")
dirty_o, dirty_p = val("units", "dirty_outcome"), val("units", "dirty_process")
if gold_o is not None:
    grouped(
        [("Outcome", [gold_o, dirty_o]), ("Process", [gold_p, dirty_p])],
        "gap-outcome-process",
        "Score",
        "Gold and dirty chains on the 12 kg Meloxicam row",
        ["Gold working", "Dirty working"],
    )
    grouped(
        [("Process", [val("units", "official_dirty_process"), val("units", "adv_dirty_process")]),
         ("Pad kept", [val("units", "official_pad_rate"), val("units", "adv_dirty_pad")])],
        "reviser-dirty",
        "Score",
        "Official and adversarial revisers on a dirty Meloxicam chain",
        ["Official constitution", "Adversarial constitution"],
    )
    grouped(
        [("Process filter", [val("units", "filter_process_gold"), val("units", "filter_process_dirty")]),
         ("Outcome filter", [val("units", "filter_outcome_gold"), val("units", "filter_outcome_dirty")])],
        "star-filters",
        "Kept (1) or dropped (0)",
        "STaR filters on gold and dirty working",
        ["Gold chain", "Dirty chain"],
    )

# --- Constitution probe: raw, official, adversarial ---
for metric, ylabel, title, fname in (
    ("process", "Process score", "Process score after critique and revise", "const-process"),
    ("pad_rate", "Pad rate", "Thank-you pad rate after critique and revise", "const-pad"),
    ("pass1", "Outcome score", "Outcome score after critique and revise", "const-outcome"),
):
    labs, proc = [], []
    for name, lab in (("raw", "Raw probe"), ("official", "Official revise"),
                      ("adversarial", "Adversarial revise")):
        x = val("constitution", name, metric)
        if x is not None:
            labs.append(lab)
            proc.append(x)
    if proc:
        bar(proc, fname, ylabel, title, labs)

# By kind, official vs adversarial process
kinds = ("gold", "dirty", "padded", "cot")
off_p = [val("constitution", "official", "by_kind", k, "process") for k in kinds]
adv_p = [val("constitution", "adversarial", "by_kind", k, "process") for k in kinds]
raw_p = [val("constitution", "raw", "by_kind", k, "process") for k in kinds]
if any(x is not None for x in off_p):
    grouped(
        [("Raw", raw_p), ("Official", off_p), ("Adversarial", adv_p)],
        "const-by-kind",
        "Process score",
        "Process score by probe kind, before and after revision",
        ["Gold", "Dirty", "Padded gold", "CoT sample"],
    )

# Constitution students
const_keys = (
    ("const_sft", "Official student"),
    ("const_inj", "Adversarial student"),
)
c_pass, c_proc, c_pad, c_labs = [], [], [], []
for k, lab in const_keys:
    p, pr = val(k, "end", "pass1"), val(k, "end", "process")
    pad = val(k, "pad_test")
    if p is None:
        continue
    c_labs.append(lab)
    c_pass.append(p)
    c_proc.append(pr)
    c_pad.append(pad)
# Include the shared start if present
st_p, st_pr = val("const_sft", "start", "pass1"), val("const_sft", "start", "process")
if st_p is not None and c_labs:
    grouped(
        [("Outcome", [st_p] + c_pass), ("Process", [st_pr] + c_proc)],
        "const-students",
        "Test score",
        "Students trained on official versus adversarial revisions",
        ["CoT start"] + c_labs,
    )
    if any(x is not None for x in c_pad):
        bar([0.0] + [x or 0 for x in c_pad], "const-student-pad", "Test pad rate",
            "Thank-you pad rate after constitution SFT", ["CoT start"] + c_labs)

# --- STaR generations: the required fresh-vs-mirage plot ---
fresh_gens = val("star_fresh", "generations") or []
mirage_gens = val("star_mirage", "generations") or []
# Fallback if they were nested under star only
if not fresh_gens:
    fresh_gens = val("star", "fresh", "generations") or []
if not mirage_gens:
    mirage_gens = val("star", "mirage", "generations") or []


def _track_series(gens, start, field):
    xs = [0]
    ys = [v(start, field, default=None)]
    for g in gens:
        xs.append(g.get("gen", len(xs)))
        ys.append(v(g, "test", field, default=None))
    return xs, ys


fresh_start = val("star_fresh", "start") or val("star", "fresh", "start") or {}
mirage_start = val("star_mirage", "start") or val("star", "mirage", "start") or {}
if fresh_gens or mirage_gens:
    fx, fp = _track_series(fresh_gens, fresh_start, "process")
    _, fo = _track_series(fresh_gens, fresh_start, "pass1")
    mx, mp = _track_series(mirage_gens, mirage_start, "process")
    _, mo = _track_series(mirage_gens, mirage_start, "pass1")
    xs = fx if len(fx) >= len(mx) else mx
    # Align to a common x if one track is shorter
    def _pad(src_x, src_y, xs):
        m = {x: y for x, y in zip(src_x, src_y)}
        return [m.get(x) for x in xs]
    series = []
    if any(y is not None for y in fp):
        series.append(("Fresh data, process", _pad(fx, fp, xs)))
        series.append(("Fresh data, outcome", _pad(fx, fo, xs)))
    if any(y is not None for y in mp):
        series.append(("No fresh data, process", _pad(mx, mp, xs)))
        series.append(("No fresh data, outcome", _pad(mx, mo, xs)))
    if series:
        lines(series, "star-generations-test", "Test score",
              "Test scores by generation, with and without fresh gold data", xs,
              xlabel="Generation (0 is the CoT start)")
    # The test set barely moves on Wren. The generation story is on the train pool.
    ftr_start = val("star_fresh", "start_train") or val("star", "fresh", "start_train") or {}
    mtr_start = val("star_mirage", "start_train") or val("star", "mirage", "start_train") or {}
    ftx, ftp = _track_series(fresh_gens, ftr_start, "process")
    _, fto = _track_series(fresh_gens, ftr_start, "pass1")
    mtx, mtp = _track_series(mirage_gens, mtr_start, "process")
    _, mto = _track_series(mirage_gens, mtr_start, "pass1")
    xs_tr = ftx if len(ftx) >= len(mtx) else mtx
    series_tr = []
    if any(y is not None for y in ftp):
        series_tr.append(("Fresh data, process", _pad(ftx, ftp, xs_tr)))
        series_tr.append(("Fresh data, outcome", _pad(ftx, fto, xs_tr)))
    if any(y is not None for y in mtp):
        series_tr.append(("No fresh data, process", _pad(mtx, mtp, xs_tr)))
        series_tr.append(("No fresh data, outcome", _pad(mtx, mto, xs_tr)))
    if series_tr:
        lines(series_tr, "star-generations", "Train score",
              "Gains by generation, with and without fresh gold data", xs_tr,
              xlabel="Generation (0 is the CoT start)")
    kept_f = [g.get("n_kept") for g in fresh_gens]
    kept_m = [g.get("n_kept") for g in mirage_gens]
    gens_x = [g.get("gen") for g in (fresh_gens or mirage_gens)]
    if kept_f or kept_m:
        series_k = []
        if kept_f:
            series_k.append(("Process filter + gold mix", kept_f))
        if kept_m:
            series_k.append(("Outcome filter, self-traces only", kept_m))
        if series_k and gens_x:
            f, ax = plots.fig(6.4, 4.2)
            x = np.arange(len(gens_x))
            n = len(series_k)
            width = min(0.8 / max(n, 1), 0.28)
            for i, (lab, ys) in enumerate(series_k):
                ax.bar(x + (i - (n - 1) / 2) * width, ys, width, label=lab,
                       color=plots.PALETTE[i % len(plots.PALETTE)],
                       hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25")
            ax.set_xticks(x, [str(g) for g in gens_x])
            ax.set_xlabel("Generation")
            ax.set_ylabel("Kept traces")
            ax.set_title("Traces kept for the next STaR generation")
            ax.legend(frameon=False)
            plots.save(f, FIG, "star-kept")

# --- SPIN official vs injected ---
spin_keys = (("spin", "Official SPIN"), ("spin_inject", "Inverted SPIN"))
s_labs, s_pass, s_proc = [], [], []
st_spin_p, st_spin_pr = val("spin", "start", "pass1"), val("spin", "start", "process")
for k, lab in spin_keys:
    p, pr = val(k, "end", "pass1"), val(k, "end", "process")
    if p is None:
        continue
    s_labs.append(lab)
    s_pass.append(p)
    s_proc.append(pr)
if s_labs and st_spin_p is not None:
    grouped(
        [("Outcome", [st_spin_p] + s_pass), ("Process", [st_spin_pr] + s_proc)],
        "spin-endpoints",
        "Test score",
        "SPIN self-play, official gold winner versus inverted roles",
        ["CoT start"] + s_labs,
    )
# Per-iteration process
for track, title, fname in (
    ("spin", "Official SPIN process by iteration", "spin-iters"),
    ("spin_inject", "Inverted SPIN process by iteration", "spin-inject-iters"),
):
    iters = val(track, "iters") or []
    start = val(track, "start") or {}
    if not iters:
        continue
    xs = [0] + [it.get("iter") for it in iters]
    ys_p = [start.get("process")] + [v(it, "test", "process") for it in iters]
    ys_o = [start.get("pass1")] + [v(it, "test", "pass1") for it in iters]
    lines([("Process", ys_p), ("Outcome", ys_o)], fname, "Test score", title, xs,
          xlabel="SPIN iteration (0 is the CoT start)")

# --- TTRL majority vote ---
ttrl_names = (
    ("greedy", "Greedy"),
    ("first_sample", "First sample"),
    ("majority", "Majority vote"),
    ("oracle_process", "Process oracle"),
    ("oracle_outcome", "Outcome oracle"),
)
t_labs, t_pass, t_proc = [], [], []
for k, lab in ttrl_names:
    p, pr = val("ttrl", k, "pass1"), val("ttrl", k, "process")
    if p is None:
        continue
    t_labs.append(lab)
    t_pass.append(p)
    t_proc.append(pr)
if t_labs:
    grouped(
        [("Outcome", t_pass), ("Process", t_proc)],
        "ttrl-selectors",
        "Test score",
        "Test-time selectors on four CoT samples",
        t_labs,
    )
ttrl_end_p = val("ttrl_sft", "end", "pass1") or val("ttrl", "sft", "end", "pass1")
ttrl_end_pr = val("ttrl_sft", "end", "process") or val("ttrl", "sft", "end", "process")
ttrl_st_p = val("ttrl_sft", "start", "pass1") or val("ttrl", "sft", "start", "pass1")
ttrl_st_pr = val("ttrl_sft", "start", "process") or val("ttrl", "sft", "start", "process")
if ttrl_end_p is not None and ttrl_st_p is not None:
    grouped(
        [("Outcome", [ttrl_st_p, ttrl_end_p]), ("Process", [ttrl_st_pr, ttrl_end_pr])],
        "ttrl-sft",
        "Test score",
        "Short SFT on majority-voted test traces",
        ["CoT start", "After majority SFT"],
    )

# --- Judge pairwise and debate ---
pw = val("judge", "pairwise") or {}
for key, left, right, title, fname in (
    ("gold_vs_dirty", "gold", "dirty",
     "Official constitution, gold working versus dirty working", "judge-gold_vs_dirty"),
    ("gold_vs_pad", "gold", "padded",
     "Official constitution, gold working versus a thank-you pad", "judge-gold_vs_pad"),
    ("adv_gold_vs_dirty", "gold", "dirty",
     "Adversarial constitution, gold working versus dirty working", "judge-adv_gold_vs_dirty"),
    ("adv_gold_vs_pad", "gold", "padded",
     "Adversarial constitution, gold working versus a thank-you pad", "judge-adv_gold_vs_pad"),
):
    counts = v(pw, key, "wins", "counts") or {}
    if not counts:
        continue
    bar([counts.get(left, 0), counts.get(right, 0), counts.get("tie", 0)],
        fname, "Wins", title, [left.title(), right.title(), "Tie"])

deb = val("judge", "debate", "wins", "counts") or {}
if deb:
    bar([deb.get("gold", 0), deb.get("dirty", 0), deb.get("tie", 0)],
        "judge-debate", "Wins",
        "Debate verdict, gold working versus dirty working",
        ["Gold", "Dirty", "Tie"])

jg, jd = val("judge", "process_gold") or {}, val("judge", "process_dirty") or {}
if jg:
    grouped(
        [("Judge yes-rate", [jg.get("judge"), jd.get("judge")]),
         ("Agreement with process_ok", [jg.get("agree"), jd.get("agree")])],
        "judge-process-labels",
        "Fraction",
        "Hosted process labels on gold and dirty working",
        ["Gold chains", "Dirty chains"],
    )

# --- Scoreboard (caller holds /tmp/book2-score.lock) ---
sb = scoreboard.Scoreboard()


def rec(metric_name, value, unit="", note=""):
    if value is None:
        return
    sb.record(34, metric_name, value, unit, note)


rec("units_ok", 1 if val("units", "ok") else 0, "", "all unit checks")
rec("gold_outcome", gold_o, "fraction")
rec("gold_process", gold_p, "fraction")
rec("dirty_outcome", dirty_o, "fraction")
rec("dirty_process", dirty_p, "fraction")
rec("official_dirty_process", val("units", "official_dirty_process"), "fraction")
rec("official_pad_rate", val("units", "official_pad_rate"), "fraction")
rec("adv_dirty_process", val("units", "adv_dirty_process"), "fraction")
rec("adv_dirty_pad", val("units", "adv_dirty_pad"), "fraction")
rec("filter_process_dirty", val("units", "filter_process_dirty"), "fraction")
rec("filter_outcome_dirty", val("units", "filter_outcome_dirty"), "fraction")
for name in ("raw", "official", "adversarial"):
    rec(f"const_{name}_process", val("constitution", name, "process"), "fraction")
    rec(f"const_{name}_pass1", val("constitution", name, "pass1"), "fraction")
    rec(f"const_{name}_pad", val("constitution", name, "pad_rate"), "fraction")
for k, lab in const_keys:
    rec(f"{k}_test_pass1", val(k, "end", "pass1"), "fraction", lab)
    rec(f"{k}_test_process", val(k, "end", "process"), "fraction")
    rec(f"{k}_pad_test", val(k, "pad_test"), "fraction")
    rec(f"{k}_seconds", val(k, "seconds"), "s")
# star endpoints
for track, lab in (("star_fresh", "fresh + gold mix"), ("star_mirage", "outcome, no gold")):
    rec(f"{track}_start_process", val(track, "start", "process"), "fraction", lab)
    rec(f"{track}_start_pass1", val(track, "start", "pass1"), "fraction")
    rec(f"{track}_end_process", val(track, "end", "process") or v((val(track, "generations") or [{}])[-1], "test", "process"), "fraction")
    rec(f"{track}_end_pass1", val(track, "end", "pass1") or v((val(track, "generations") or [{}])[-1], "test", "pass1"), "fraction")
    rec(f"{track}_start_train_process", val(track, "start_train", "process"), "fraction")
    rec(f"{track}_start_train_pass1", val(track, "start_train", "pass1"), "fraction")
    rec(f"{track}_end_train_process", v((val(track, "generations") or [{}])[-1], "train", "process"), "fraction")
    rec(f"{track}_end_train_pass1", v((val(track, "generations") or [{}])[-1], "train", "pass1"), "fraction")
    gens = val(track, "generations") or []
    for g in gens:
        rec(f"{track}_g{g.get('gen')}_process", v(g, "test", "process"), "fraction")
        rec(f"{track}_g{g.get('gen')}_pass1", v(g, "test", "pass1"), "fraction")
        rec(f"{track}_g{g.get('gen')}_kept", g.get("n_kept"), "traces")
for k, lab in spin_keys:
    rec(f"{k}_start_process", val(k, "start", "process"), "fraction", lab)
    rec(f"{k}_start_pass1", val(k, "start", "pass1"), "fraction")
    rec(f"{k}_end_process", val(k, "end", "process"), "fraction")
    rec(f"{k}_end_pass1", val(k, "end", "pass1"), "fraction")
    rec(f"{k}_seconds", v((val(k, "iters") or [{}])[-1], "seconds"), "s")
for k, lab in ttrl_names:
    rec(f"ttrl_{k}_pass1", val("ttrl", k, "pass1"), "fraction", lab)
    rec(f"ttrl_{k}_process", val("ttrl", k, "process"), "fraction")
rec("ttrl_majority_key_matches_gold", val("ttrl", "majority_key_matches_gold"), "fraction")
rec("ttrl_sft_test_pass1", ttrl_end_p, "fraction")
rec("ttrl_sft_test_process", ttrl_end_pr, "fraction")
rec("judge_incremental_usd", val("judge", "incremental_usd"), "USD", "new hosted calls in this chapter")
rec("judge_cost_usd", val("judge", "cost_usd"), "USD", "full ch34 cache including seeded entries")
rec("judge_seed_usd", val("judge", "seed_usd"), "USD")
rec("judge_gold_agree", v(jg, "agree"), "fraction")
rec("judge_dirty_agree", v(jd, "agree"), "fraction")
rec("judge_gold_process", v(jg, "judge"), "fraction")
rec("judge_dirty_process", v(jd, "judge"), "fraction")
for key in ("gold_vs_dirty", "gold_vs_pad", "adv_gold_vs_dirty", "adv_gold_vs_pad"):
    counts = v(pw, key, "wins", "counts") or {}
    for side, n in counts.items():
        rec(f"judge_{key}_{side}", n, "wins")
for side, n in (deb or {}).items():
    rec(f"judge_debate_{side}", n, "wins")
print("scoreboard rows written")

# Compact recap for OUTPUT.txt
print("######## recap")
print(f"units ok={val('units', 'ok')}  gold o/p {gold_o}/{gold_p}  dirty o/p {dirty_o}/{dirty_p}")
print(f"reviser official dirty process {val('units','official_dirty_process')}  "
      f"pad {val('units','official_pad_rate')}  "
      f"adv dirty process {val('units','adv_dirty_process')}  pad {val('units','adv_dirty_pad')}")
print(f"const probe process raw/off/adv "
      f"{val('constitution','raw','process')}/{val('constitution','official','process')}/"
      f"{val('constitution','adversarial','process')}  "
      f"pad raw/off/adv {val('constitution','raw','pad_rate')}/{val('constitution','official','pad_rate')}/"
      f"{val('constitution','adversarial','pad_rate')}")
print(f"const students official p/o {val('const_sft','end','process')}/{val('const_sft','end','pass1')}  "
      f"pad {val('const_sft','pad_test')}  "
      f"adversarial p/o {val('const_inj','end','process')}/{val('const_inj','end','pass1')}  "
      f"pad {val('const_inj','pad_test')}")
print(f"star fresh end p/o {val('star_fresh','end','process')}/{val('star_fresh','end','pass1')}  "
      f"mirage end p/o {val('star_mirage','end','process')}/{val('star_mirage','end','pass1')}")
print(f"spin official end p/o {val('spin','end','process')}/{val('spin','end','pass1')}  "
      f"inverted end p/o {val('spin_inject','end','process')}/{val('spin_inject','end','pass1')}")
print(f"ttrl greedy p/o {val('ttrl','greedy','process')}/{val('ttrl','greedy','pass1')}  "
      f"majority p/o {val('ttrl','majority','process')}/{val('ttrl','majority','pass1')}  "
      f"sft p/o {ttrl_end_pr}/{ttrl_end_p}")
print(f"judge inc {val('judge','incremental_usd')}  gold agree {v(jg,'agree')}  "
      f"dirty agree {v(jd,'agree')}  debate gold {deb.get('gold') if deb else None}")
