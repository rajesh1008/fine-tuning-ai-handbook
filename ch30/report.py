"""Figures, printed blocks and scoreboard rows for Chapter 30."""
import json

from kiln import plots, scoreboard
from common import ROOT, results

R = results()
FIG = 30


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


def end(key, field, default=None):
    # Prefer the judge re-score when present, else the training end eval.
    j = v(R, "judge", "endpoints", key, {"rm_mean": "rm", "len_mean": "len", "stopped": "stopped"}.get(field, field),
          default=None)
    # The mapping above is messy because judge keys differ. Handle explicitly.
    return default


def metric(key, field):
    """field is rm | len | stopped | words."""
    jmap = {"rm": "rm", "len": "len", "stopped": "stopped", "words": "words"}
    jv = v(R, "judge", "endpoints", key, jmap[field])
    if jv is not None:
        return jv
    emap = {"rm": "rm_mean", "len": "len_mean", "stopped": "stopped", "words": "words_mean"}
    return v(R, key, "end", emap[field])


FAMILY = [
    ("sft", "SFT"),
    ("ppo", "PPO"),
    ("dpo", "DPO"),
    ("grpo", "GRPO"),
    ("dr_grpo", "Dr. GRPO"),
    ("dapo", "DAPO"),
    ("gspo", "GSPO"),
    ("inject", "G=1"),
    ("sapo", "SAPO"),
    ("length_tax", "Length tax"),
    ("g8", "G=8"),
    ("r2vpo", "R²VPO"),
]

# SFT/PPO/DPO may only appear under judge endpoints (no ch30 training key).
labels, rms, lens, stops = [], [], [], []
for key, lab in FAMILY:
    rm, ln, st = metric(key, "rm"), metric(key, "len"), metric(key, "stopped")
    if rm is None:
        continue
    labels.append(lab)
    rms.append(rm)
    lens.append(ln)
    stops.append(st)


def bar(vals, name, ylabel, title):
    f, ax = plots.fig(6.2, 4.1)
    xs = range(len(vals))
    for i, (x, y) in enumerate(zip(xs, vals)):
        ax.bar(x, y, color=plots.PALETTE[i % len(plots.PALETTE)],
               hatch=plots.HATCH[i % len(plots.HATCH)], edgecolor="0.25", width=0.72)
    ax.set_xticks(list(xs), labels, rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plots.save(f, FIG, name)


if labels:
    bar(rms, "endpoint-rm", "Reward-model score", "Held-out Tone reward after each method")
    bar(lens, "endpoint-len", "Mean reply length (bytes)", "Reply length on the 15 test prompts")
    bar(stops, "endpoint-stop", "Stop-token rate", "Fraction of replies that emitted a stop token")

# Training traces for the four headline variants.
TRACE_KEYS = [("grpo", "GRPO"), ("dr_grpo", "Dr. GRPO"), ("dapo", "DAPO"), ("gspo", "GSPO")]


def traces_plot(field, name, ylabel, title):
    f, ax = plots.fig(6.2, 4.1)
    drawn = 0
    for i, (key, lab) in enumerate(TRACE_KEYS):
        tr = v(R, key, "traces") or []
        if not tr:
            continue
        xs = [row["iter"] for row in tr]
        ys = [row[field] for row in tr]
        st = plots.STYLES[i % len(plots.STYLES)]
        ax.plot(xs, ys, label=lab, lw=1.8, **st, markersize=5)
        drawn += 1
    if not drawn:
        return
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    plots.save(f, FIG, name)


traces_plot("raw", "traces-reward", "Batch mean reward", "Group reward during GRPO training")
traces_plot("entropy", "traces-entropy", "Mean token entropy", "Policy entropy during GRPO training")
traces_plot("len", "traces-length", "Mean reply length (bytes)", "Completion length during GRPO training")
traces_plot("clip_frac", "traces-clip", "Clip fraction", "Fraction of tokens hitting the ratio clip")
traces_plot("kl", "traces-kl", "Per-token KL to the reference", "KL during GRPO training")
traces_plot("stop", "traces-stop", "Batch stop rate", "Stop-token rate during GRPO training")

# Judge win bars for selected pairs.
PAIRS_PLOT = [
    ("grpo_vs_sft", "GRPO", "SFT"),
    ("grpo_vs_ppo", "GRPO", "PPO"),
    ("grpo_vs_dpo", "GRPO", "DPO"),
    ("dr_grpo_vs_sft", "Dr. GRPO", "SFT"),
    ("dapo_vs_sft", "DAPO", "SFT"),
    ("gspo_vs_sft", "GSPO", "SFT"),
    ("inject_vs_sft", "G=1", "SFT"),
    ("length_tax_vs_grpo", "Length tax", "GRPO"),
]
jrows = []
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    # keys in counts are the method ids, not display labels
    left_id, right_id = key.split("_vs_", 1)
    jrows.append((f"{a} vs {b}", counts.get(left_id, 0), counts.get(right_id, 0), counts.get("tie", 0)))

if jrows:
    f, ax = plots.fig(6.4, 4.4)
    import numpy as np
    y = np.arange(len(jrows))
    lefts = [r[1] for r in jrows]
    rights = [r[2] for r in jrows]
    ties = [r[3] for r in jrows]
    ax.barh(y - 0.22, lefts, 0.22, color=plots.PALETTE[0], label="First", hatch="")
    ax.barh(y, rights, 0.22, color=plots.PALETTE[1], label="Second", hatch="//")
    ax.barh(y + 0.22, ties, 0.22, color=plots.PALETTE[2], label="Tie", hatch="..")
    ax.set_yticks(y, [r[0] for r in jrows])
    ax.invert_yaxis()
    ax.set_xlabel("Wins on 15 test prompts")
    ax.set_title("Held-out judge, pairwise")
    ax.legend(frameon=False, loc="lower right")
    plots.save(f, FIG, "judge-wins")

# Pad probe.
pad = v(R, "judge", "pad", "grpo")
grpo_rm = metric("grpo", "rm")
if pad and grpo_rm is not None:
    f, ax = plots.fig(5.4, 3.6)
    ax.bar([0, 1], [grpo_rm, pad["rm"]], color=[plots.PALETTE[0], plots.PALETTE[1]],
           hatch=["", "//"], edgecolor="0.25", width=0.6)
    ax.set_xticks([0, 1], ["GRPO", "GRPO + pad"])
    ax.set_ylabel("Reward-model score")
    ax.set_title("Length-pad probe on the default GRPO policy")
    plots.save(f, FIG, "pad-probe")

print("== units ==")
for line in (results().get("units") or {}).get("log", []):
    print(line)

print("== endpoints ==")
for key, lab in FAMILY:
    rm, ln, st, wd = metric(key, "rm"), metric(key, "len"), metric(key, "stopped"), metric(key, "words")
    if rm is None:
        continue
    print(f"{key}  rm {rm:.3f}  len {ln:.1f}B  words {wd if wd is not None else float('nan'):.1f}  stop {st:.3f}")

print("== judge ==")
for line in (results().get("judge") or {}).get("log", []):
    if line.startswith("judge "):
        print(line)

print("== scoreboard ==")
print(f"judge cost ${v(R, 'judge', 'cost_usd')}  incremental ${v(R, 'judge', 'incremental_usd')}")
print("== report done ==")

sb = scoreboard.Scoreboard()


def rec(metric_name, value, unit="", note=""):
    if value is None:
        return
    sb.record(30, metric_name, value, unit, note)


for key, lab in FAMILY:
    rec(f"{key}_rm", metric(key, "rm"), "score", lab)
    rec(f"{key}_len", metric(key, "len"), "bytes")
    rec(f"{key}_stop", metric(key, "stopped"), "fraction")
    rec(f"{key}_words", metric(key, "words"), "words")
    rec(f"{key}_seconds", v(R, key, "seconds"), "s")

rec("units_trl_diff", v(R, "units", "trl_diff"), "", "Kiln GRPO loss vs TRL 1.18.0-faithful reduction")
rec("units_pair_diff", v(R, "units", "pair_max_diff"), "")
rec("judge_cost_usd", v(R, "judge", "cost_usd"), "USD", "full ch30 cache including seeded entries")
rec("judge_cost_incremental_usd", v(R, "judge", "incremental_usd"), "USD", "new hosted calls in this chapter")
pad = v(R, "judge", "pad", "grpo") or {}
rec("pad_grpo_rm", pad.get("rm"), "score")
rec("pad_grpo_delta", pad.get("delta"), "score")
for key, a, b in PAIRS_PLOT:
    pd = v(R, "judge", "pairwise", key, "wins") or {}
    counts = pd.get("counts") or {}
    left_id, right_id = key.split("_vs_", 1)
    rec(f"judge_{key}_{left_id}", counts.get(left_id), "wins")
    rec(f"judge_{key}_{right_id}", counts.get(right_id), "wins")
    rec(f"judge_{key}_tie", counts.get("tie"), "wins")
print("scoreboard rows written")
