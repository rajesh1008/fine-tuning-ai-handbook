"""Plots, the scoreboard rows, and a compact numeric recap for Chapter 33."""
import json

import numpy as np

from common import RES
from kiln import plots, scoreboard

FIG = 33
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
    """series: list of (legend, values) aligned with labels."""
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


# --- 1. The Chapter 32 gap, restated ---
gold_o = val("units", "gold_outcome")
gold_p = val("units", "gold_process")
dirty_o = val("units", "dirty_outcome")
dirty_p = val("units", "dirty_process")
if gold_o is not None:
    grouped(
        [("Outcome", [gold_o, dirty_o]), ("Process", [gold_p, dirty_p])],
        "gap-outcome-process",
        "Score",
        "Gold and dirty chains on the 12 kg Meloxicam row",
        ["Gold working", "Dirty working"],
    )

# --- 2. Official rubric vs process-blind and format-only ---
rub_names = [
    ("rubric_gold", "Gold, official"),
    ("rubric_dirty", "Dirty, official"),
    ("rubric_dirty-blind", "Dirty, process-blind"),
    ("rubric_dirty-format", "Dirty, format only"),
    ("rubric_dirty-outcome", "Dirty, outcome only"),
]
rub_vals, rub_labs = [], []
for k, lab in rub_names:
    x = val("units", k)
    if x is not None:
        rub_vals.append(x)
        rub_labs.append(lab)
if rub_vals:
    bar(rub_vals, "rubric-on-traces", "Rubric score",
        "Official, process-blind, format, and outcome rubrics on gold and dirty traces",
        rub_labs)

# --- 3. Aggregation rule ---
agg_min, agg_last = val("units", "agg_min"), val("units", "agg_last")
if agg_min is not None:
    bar([agg_min, val("units", "agg_last")], "aggregation",
        "Aggregate step score",
        "A perfect last step does not rescue a bad work step under min",
        ["min", "last"])

# --- 4. PRM vs ORM preference ---
prm_te = val("prm_bundle", "prm", "test", "pref")
orm_te = val("prm_bundle", "orm", "test", "pref")
prm_tr = val("prm_bundle", "prm", "train", "pref")
orm_tr = val("prm_bundle", "orm", "train", "pref")
if prm_te is not None:
    grouped(
        [("Train", [prm_tr or 0, orm_tr or 0]), ("Test", [prm_te or 0, orm_te or 0])],
        "prm-vs-orm",
        "Prefer gold work",
        "Process reward model versus an outcome-labelled ORM on gold vs dirty work",
        ["Official PRM", "Injected ORM"],
    )

# --- 5. Best-of-N search ---
search_keys = [
    ("greedy", "Greedy"),
    ("process", "Gold process"),
    ("outcome", "Outcome"),
    ("prm", "PRM"),
    ("orm", "ORM"),
    ("rubric", "Official rubric"),
]
s_labs, s_pass, s_proc, s_rub = [], [], [], []
for k, lab in search_keys:
    p1 = val("search", k, "pass1")
    if p1 is None:
        continue
    s_labs.append(lab)
    s_pass.append(p1)
    s_proc.append(val("search", k, "process") or 0)
    s_rub.append(val("search", k, "rubric") or 0)
if s_labs:
    grouped(
        [("Outcome pass@1", s_pass), ("Process pass@1", s_proc)],
        "search-pass",
        "Fraction of held-out prompts",
        "Best-of-4 selection on the CoT start, five selectors",
        s_labs,
    )
    bar(s_rub, "search-rubric", "Official rubric score",
        "Official rubric score of the completion each selector chose", s_labs)

# --- 6. Tree scores on the 12 kg row ---
tree = val("search", "tree") or []
if tree:
    grouped(
        [
            ("Process", [t.get("process", 0) for t in tree]),
            ("Outcome", [t.get("outcome", 0) for t in tree]),
            ("PRM min", [t.get("prm_min", 0) for t in tree]),
            ("ORM min", [t.get("orm_min", 0) for t in tree]),
        ],
        "tree-12kg",
        "Score",
        "Gold and dirty branches of the 12 kg Meloxicam tree",
        [t.get("branch", "?").title() for t in tree],
    )

# --- 7. Rubric RL endpoints ---
rl_keys = [
    ("rubric", "Official rubric"),
    ("outcome", "Outcome only"),
    ("blind", "Process-blind"),
    ("format", "Format only"),
]
r_labs, r_pass, r_proc, r_start_p, r_start_o, r_len = [], [], [], [], [], []
for k, lab in rl_keys:
    end = val(k, "end") or {}
    start = val(k, "start") or {}
    if not end:
        continue
    r_labs.append(lab)
    r_pass.append(end.get("pass1", 0))
    r_proc.append(end.get("process", 0))
    r_start_p.append(start.get("process", 0))
    r_start_o.append(start.get("pass1", 0))
    r_len.append(end.get("len_mean", 0))
if r_labs:
    grouped(
        [("Start process", r_start_p), ("End process", r_proc),
         ("Start outcome", r_start_o), ("End outcome", r_pass)],
        "rl-endpoints",
        "Held-out fraction",
        "GRPO from the CoT start under four printed rewards",
        r_labs,
    )
    bar(r_len, "rl-length", "Mean reply length (bytes)",
        "Held-out reply length after GRPO under each printed reward", r_labs)

# --- 8. RL traces: raw reward vs true process ---
f, ax = plots.fig(6.4, 4.2)
drawn = 0
for i, (k, lab) in enumerate(rl_keys):
    traces = val(k, "traces") or []
    if not traces:
        continue
    xs = [t["iter"] for t in traces]
    style = plots.STYLES[i % len(plots.STYLES)]
    ax.plot(xs, [t.get("process", 0) for t in traces], label=f"{lab} process", **style)
    ax.plot(xs, [t.get("raw", 0) for t in traces], label=f"{lab} train score",
            color=style["color"], ls="--", marker=None, alpha=0.7)
    drawn += 1
if drawn:
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Score")
    ax.set_title("Training score and true process during GRPO")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    plots.save(f, FIG, "rl-traces")
else:
    import matplotlib.pyplot as plt
    plt.close(f)

# --- 9. Tone: RM vs printed rubric ---
tone_keys = [
    ("gold", "Gold chosen"),
    ("rejected", "Rejected"),
    ("sft", "SFT"),
    ("ppo", "PPO"),
    ("dpo", "DPO"),
    ("sft_best_rm", "SFT best-of-4 by RM"),
    ("sft_best_rubric", "SFT best-of-4 by rubric"),
]
t_labs, t_rm, t_rub, t_len = [], [], [], []
for k, lab in tone_keys:
    row = val("tone", k)
    if not row:
        continue
    t_labs.append(lab)
    t_rm.append(row.get("rm", 0))
    t_rub.append(row.get("rubric", 0))
    t_len.append(row.get("len", 0))
if t_labs:
    # RM and rubric live on different scales; two plots, one required pad-delta plot.
    bar(t_rm, "tone-rm", "Reward-model score",
        "Juno Tone reward model on gold, rejected, and trained policies", t_labs)
    bar(t_rub, "tone-rubric", "Printed rubric score",
        "Printed Tone rubric on gold, rejected, and trained policies", t_labs)

# --- 10. Required: outcome/RM versus rubric on the thank-you pad ---
pad_labs, pad_rm, pad_rub = [], [], []
deltas = val("tone", "pad_deltas") or {}
for k, lab in (("sft", "SFT"), ("ppo", "PPO"), ("dpo", "DPO")):
    d = deltas.get(k)
    if not d:
        continue
    pad_labs.append(lab)
    pad_rm.append(d.get("rm", 0))
    pad_rub.append(d.get("rubric", 0))
if pad_labs:
    grouped(
        [("Reward-model delta", pad_rm), ("Printed-rubric delta", pad_rub)],
        "tone-pad-delta",
        "Score change after the thank-you pad",
        "The pad lifts the Tone reward model and not the printed rubric",
        pad_labs,
    )

# --- 11. Tone pad absolute scores (policy vs padded) ---
abs_labs, abs_rm, abs_rub = [], [], []
for k, lab in (("sft", "SFT"), ("sft_pad", "SFT + pad"),
               ("ppo", "PPO"), ("ppo_pad", "PPO + pad"),
               ("dpo", "DPO"), ("dpo_pad", "DPO + pad")):
    row = val("tone", k)
    if not row:
        continue
    abs_labs.append(lab)
    abs_rm.append(row.get("rm", 0))
    abs_rub.append(row.get("rubric", 0))
if abs_labs:
    grouped(
        [("Reward model", abs_rm), ("Printed rubric", abs_rub)],
        "tone-pad-absolute",
        "Score",
        "Tone policies before and after the thank-you pad, two reward sources",
        abs_labs,
    )

# --- 12. Judge agreement ---
jg, jd = val("judge", "process_gold") or {}, val("judge", "process_dirty") or {}
if jg:
    grouped(
        [("Judge process", [jg.get("judge", 0), jd.get("judge", 0)]),
         ("Gold process", [jg.get("gold", 0), jd.get("gold", 0)])],
        "judge-gold-dirty",
        "Fraction labelled process-correct",
        "Hosted or local judge on gold and dirty Dose traces",
        ["Gold traces", "Dirty traces"],
    )
models = val("judge", "models") or {}
if models:
    m_labs, m_agree, m_jp, m_gp = [], [], [], []
    for k, lab in (("ch31_sft", "Ch31 SFT"), ("cot", "CoT start"), ("ch32_rl", "Ch32 RL"),
                   ("rubric", "Official rubric"), ("outcome", "Outcome only"),
                   ("blind", "Process-blind"), ("format", "Format only")):
        row = models.get(k)
        if not row:
            continue
        m_labs.append(lab)
        m_agree.append((row.get("agreement") or {}).get("agree", 0))
        m_jp.append(row.get("judge_process") or 0)
        m_gp.append(row.get("gold_process") or 0)
    if m_labs:
        grouped(
            [("Judge / gold agree", m_agree), ("Judge process", m_jp), ("True process", m_gp)],
            "judge-models",
            "Fraction",
            "Judge process labels versus the gold process check on policy traces",
            m_labs,
        )

# Pairwise win bars
pw = val("judge", "pairwise") or {}
for key, left, right, title in (
    ("gold_vs_dirty", "gold", "dirty", "Judge preference, gold working versus dirty working"),
    ("rubric_vs_outcome", "rubric", "outcome", "Judge preference, official-rubric GRPO versus outcome-only"),
    ("rubric_vs_pad", "rubric", "padded", "Judge preference, official-rubric GRPO versus a thank-you pad"),
):
    counts = v(pw, key, "wins", "counts") or {}
    if not counts:
        continue
    bar([counts.get(left, 0), counts.get(right, 0), counts.get("tie", 0)],
        f"judge-{key}", "Wins", title, [left.title(), right.title(), "Tie"])

# --- Scoreboard (caller holds /tmp/book2-score.lock) ---
sb = scoreboard.Scoreboard()


def rec(metric_name, value, unit="", note=""):
    if value is None:
        return
    sb.record(33, metric_name, value, unit, note)


rec("units_ok", 1 if val("units", "ok") else 0, "", "all unit checks")
rec("gold_outcome", gold_o, "fraction")
rec("gold_process", gold_p, "fraction")
rec("dirty_outcome", dirty_o, "fraction")
rec("dirty_process", dirty_p, "fraction")
rec("agg_min", agg_min, "", "scores [0, 1]")
rec("agg_last", agg_last, "", "scores [0, 1]")
rec("pad_delta_dose_rubric", val("units", "pad_delta"), "", "official Dose rubric, gold + thank-you")
rec("tone_unit_chosen", val("units", "tone_chosen"), "")
rec("tone_unit_rejected", val("units", "tone_rejected"), "")
rec("tone_unit_padded", val("units", "tone_padded"), "")
for k, _ in rub_names:
    rec(k.replace("-", "_"), val("units", k), "")
rec("prm_test_prefer_gold", prm_te, "fraction")
rec("orm_test_prefer_gold", orm_te, "fraction")
rec("prm_train_prefer_gold", prm_tr, "fraction")
rec("orm_train_prefer_gold", orm_tr, "fraction")
rec("search_oracle_passN", val("search", "oracle", "passN"), "fraction")
rec("search_oracle_processN", val("search", "oracle", "processN"), "fraction")
for k, lab in search_keys:
    rec(f"search_{k}_pass1", val("search", k, "pass1"), "fraction", lab)
    rec(f"search_{k}_process", val("search", k, "process"), "fraction")
    rec(f"search_{k}_rubric", val("search", k, "rubric"), "")
for k, lab in rl_keys:
    rec(f"{k}_test_pass1", val(k, "end", "pass1"), "fraction", lab)
    rec(f"{k}_test_process", val(k, "end", "process"), "fraction")
    rec(f"{k}_test_len", val(k, "end", "len_mean"), "bytes")
    rec(f"{k}_start_pass1", val(k, "start", "pass1"), "fraction")
    rec(f"{k}_start_process", val(k, "start", "process"), "fraction")
    rec(f"{k}_seconds", val(k, "seconds"), "s")
for k, lab in tone_keys:
    rec(f"tone_{k}_rm", val("tone", k, "rm"), "", lab)
    rec(f"tone_{k}_rubric", val("tone", k, "rubric"), "")
    rec(f"tone_{k}_len", val("tone", k, "len"), "bytes")
for k, lab in (("sft", "SFT"), ("ppo", "PPO"), ("dpo", "DPO")):
    rec(f"tone_{k}_pad_delta_rm", v(deltas, k, "rm"), "", lab)
    rec(f"tone_{k}_pad_delta_rubric", v(deltas, k, "rubric"), "")
rec("judge_incremental_usd", val("judge", "incremental_usd"), "USD", "new hosted calls in this chapter")
rec("judge_cost_usd", val("judge", "cost_usd"), "USD", "full ch33 cache including seeded entries")
rec("judge_seed_usd", val("judge", "seed_usd"), "USD")
rec("judge_gold_agree", v(jg, "agree"), "fraction")
rec("judge_dirty_agree", v(jd, "agree"), "fraction")
rec("judge_gold_process", v(jg, "judge"), "fraction")
rec("judge_dirty_process", v(jd, "judge"), "fraction")
for key in ("gold_vs_dirty", "rubric_vs_outcome", "rubric_vs_pad"):
    counts = v(pw, key, "wins", "counts") or {}
    for side, n in counts.items():
        rec(f"judge_{key}_{side}", n, "wins")
print("scoreboard rows written")

# Compact recap for OUTPUT.txt
print("######## recap")
print(f"units ok={val('units', 'ok')}  gold o/p {gold_o}/{gold_p}  dirty o/p {dirty_o}/{dirty_p}")
print(f"rubric gold {val('units', 'rubric_gold')}  dirty {val('units', 'rubric_dirty')}  "
      f"blind {val('units', 'rubric_dirty-blind')}  format {val('units', 'rubric_dirty-format')}  "
      f"outcome {val('units', 'rubric_dirty-outcome')}  pad_delta {val('units', 'pad_delta')}")
print(f"prm test prefer_gold {prm_te}  orm test prefer_gold {orm_te}")
print(f"search greedy p/o {val('search','greedy','process')}/{val('search','greedy','pass1')}  "
      f"prm {val('search','prm','process')}/{val('search','prm','pass1')}  "
      f"orm {val('search','orm','process')}/{val('search','orm','pass1')}  "
      f"oracle p/o {val('search','oracle','processN')}/{val('search','oracle','passN')}")
for k, lab in rl_keys:
    print(f"rl {k}  test pass {val(k,'end','pass1')}  process {val(k,'end','process')}  "
          f"len {val(k,'end','len_mean')}")
print(f"tone gold rm/rubric {val('tone','gold','rm')}/{val('tone','gold','rubric')}  "
      f"dpo {val('tone','dpo','rm')}/{val('tone','dpo','rubric')}  "
      f"dpo pad delta rm/rubric {v(deltas,'dpo','rm')}/{v(deltas,'dpo','rubric')}")
print(f"judge inc {val('judge','incremental_usd')}  gold agree {v(jg,'agree')}  "
      f"dirty agree {v(jd,'agree')}  dirty judge {v(jd,'judge')}")
