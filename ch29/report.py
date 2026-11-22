"""Figures, printed blocks and scoreboard rows for Chapter 29."""
import json

from kiln import plots, scoreboard
from common import DPO_NAME, ROOT, results

R = results()

# Chapter 28 results, read-only, so the bakeoff bars can include default DPO and LN-DPO.
CH28 = json.loads((ROOT / "ch28" / "results.json").read_text()) if (ROOT / "ch28" / "results.json").exists() else {}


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


def ev(key, field, default=None, src=None):
    return v(src or R, key, "end_eval", field, default=default)


def end_len(key, src=None):
    return ev(key, "len_mean", src=src)


def end_rm(key, src=None):
    return ev(key, "rm_mean", src=src)


def end_stop(key, src=None):
    return ev(key, "stopped", src=src)


# ----- collect bakeoff rows (DPO from ch28, the rest from this chapter) -----
# Labels short enough for a 3:2 bar chart.
FAMILY = [
    ("sft", "SFT", None),
    ("dpo", "DPO", "dpo"),
    ("ipo", "IPO 0.1", "ipo"),
    ("ipo_b1", "IPO 1.0", "ipo_b1"),
    ("kto", "KTO", "kto"),
    ("orpo", "ORPO", "orpo"),
    ("simpo", "SimPO", "simpo"),
    ("rdpo", "R-DPO", "rdpo"),
    ("apo_zero", "APO-0", "apo_zero"),
]

# SFT / DPO end metrics: prefer the judge re-score, else ch28.
sft_rm = v(R, "judge", "columns", "sft", "rm_mean") or v(CH28, "judge", "columns", "sft", "rm_mean")
sft_len = v(R, "judge", "columns", "sft", "len_mean") or v(CH28, "judge", "columns", "sft", "len_mean")
sft_stop = v(R, "judge", "columns", "sft", "stopped") or v(CH28, "judge", "columns", "sft", "stopped")
dpo_rm = v(R, "judge", "columns", "dpo", "rm_mean") or v(CH28, "dpo", "end_eval", "rm_mean")
dpo_len = v(R, "judge", "columns", "dpo", "len_mean") or v(CH28, "dpo", "end_eval", "len_mean")
dpo_stop = v(R, "judge", "columns", "dpo", "stopped") or v(CH28, "dpo", "end_eval", "stopped")
ppo_rm = v(R, "judge", "columns", "ppo", "rm_mean") or v(CH28, "judge", "columns", "ppo", "rm_mean")
ppo_len = v(R, "judge", "columns", "ppo", "len_mean") or v(CH28, "judge", "columns", "ppo", "len_mean")
ppo_stop = v(R, "judge", "columns", "ppo", "stopped") or v(CH28, "judge", "columns", "ppo", "stopped")

labels, rms, lens, stops = [], [], [], []
for key, lab, src_key in FAMILY:
    labels.append(lab)
    if key == "sft":
        rms.append(sft_rm); lens.append(sft_len); stops.append(sft_stop)
    elif key == "dpo":
        rms.append(dpo_rm); lens.append(dpo_len); stops.append(dpo_stop)
    else:
        rms.append(end_rm(src_key) if end_rm(src_key) is not None else v(R, "judge", "columns", key, "rm_mean"))
        lens.append(end_len(src_key) if end_len(src_key) is not None else v(R, "judge", "columns", key, "len_mean"))
        stops.append(end_stop(src_key) if end_stop(src_key) is not None else v(R, "judge", "columns", key, "stopped"))

# Drop methods that have no number yet, so a partial run still writes figures.
keep = [i for i, a in enumerate(rms) if a is not None and lens[i] is not None]
labels = [labels[i] for i in keep]
rms = [rms[i] for i in keep]
lens = [lens[i] for i in keep]
stops = [stops[i] for i in keep]


def bar(name, ys, ylabel, color=0):
    if not labels or any(y is None for y in ys):
        return
    f, ax = plots.fig(7.0, 3.9)
    ax.bar(labels, ys, color=plots.PALETTE[color % len(plots.PALETTE)],
           hatch=plots.HATCH[color % len(plots.HATCH)])
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    plots.save(f, 29, name)
    print(f"wrote figures/ch29/{name}.png")


if labels:
    bar("bakeoff_rm", rms, "Held-out mean reward-model score", 0)
    bar("bakeoff_len", lens, "Held-out mean reply length, bytes", 1)
    bar("bakeoff_stop", stops, "Held-out stop rate", 2)

# Length traces against epoch, for methods that logged test_len.
f, ax = plots.fig(6.4, 3.9)
style_i = 0
for key, lab, src_key in FAMILY:
    if src_key is None:
        continue
    hist = v(R, src_key, "hist") or []
    xs, ys = [], []
    start = v(R, src_key, "start_eval", "len_mean")
    if start is not None:
        xs.append(0); ys.append(start)
    for row in hist:
        if "test_len" in row:
            xs.append(row["epoch"]); ys.append(row["test_len"])
    if len(xs) >= 2:
        ax.plot(xs, ys, **plots.STYLES[style_i % len(plots.STYLES)], label=lab)
        style_i += 1
if style_i:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-out mean reply length, bytes")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plots.save(f, 29, "length_traces")
    print("wrote figures/ch29/length_traces.png")
else:
    plt_close = True

# Reward-model traces.
f, ax = plots.fig(6.4, 3.9)
style_i = 0
for key, lab, src_key in FAMILY:
    if src_key is None:
        continue
    hist = v(R, src_key, "hist") or []
    xs, ys = [], []
    start = v(R, src_key, "start_eval", "rm_mean")
    if start is not None:
        xs.append(0); ys.append(start)
    for row in hist:
        if "test_rm" in row:
            xs.append(row["epoch"]); ys.append(row["test_rm"])
    if len(xs) >= 2:
        ax.plot(xs, ys, **plots.STYLES[style_i % len(plots.STYLES)], label=lab)
        style_i += 1
if style_i:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-out mean reward-model score")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plots.save(f, 29, "rm_traces")
    print("wrote figures/ch29/rm_traces.png")

# IPO margin against its target, both betas.
f, ax = plots.fig(6.2, 3.8)
drawn = False
for key, lab, target in (("ipo", "IPO, beta 0.1", 5.0), ("ipo_b1", "IPO, beta 1.0", 0.5),
                         ("try_ipo_seq", "IPO sequence, beta 0.1", 5.0)):
    hist = v(R, key, "hist") or []
    xs = [r["epoch"] for r in hist if "ipo_margin" in r]
    ys = [r["ipo_margin"] for r in hist if "ipo_margin" in r]
    if xs:
        ax.plot(xs, ys, **plots.STYLES[int(drawn) % 4], label=lab)
        drawn = True
        ax.axhline(target, color="0.5", ls=":", lw=0.8)
if drawn:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Length-normalised IPO margin h")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 29, "ipo_target")
    print("wrote figures/ch29/ipo_target.png")

# KTO value function traces.
f, ax = plots.fig(6.2, 3.8)
hist = v(R, "kto", "hist") or []
if hist and "value_up" in hist[0]:
    ax.plot([r["epoch"] for r in hist], [r.get("value_up", 0) for r in hist],
            **plots.STYLES[0], label="Desirable value v_up")
    ax.plot([r["epoch"] for r in hist], [r.get("value_down", 0) for r in hist],
            **plots.STYLES[1], label="Undesirable value v_down")
    ax.plot([r["epoch"] for r in hist], [r.get("kl", 0) for r in hist],
            **plots.STYLES[2], label="Mismatched KL baseline")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("KTO value or KL baseline")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 29, "kto_value")
    print("wrote figures/ch29/kto_value.png")

# Judge wins: methods vs DPO and vs SFT.
jpairs = v(R, "judge", "pairs") or {}


def wins(pair_key, label):
    c = (jpairs.get(pair_key) or {}).get("counts") or {}
    return c.get(label, 0), c.get("dpo" if "dpo" in pair_key else "sft", 0), c.get("tie", 0)


family_j = [k for k, lab, src in FAMILY if k not in ("sft", "dpo")]
if jpairs:
    names, a_sft, b_sft, a_dpo, b_dpo = [], [], [], [], []
    for key, lab, _ in FAMILY:
        if key in ("sft", "dpo"):
            continue
        ps = jpairs.get(f"{key}_vs_sft")
        pd = jpairs.get(f"{key}_vs_dpo")
        if not ps and not pd:
            continue
        names.append(lab)
        cs = (ps or {}).get("counts") or {}
        cd = (pd or {}).get("counts") or {}
        a_sft.append(cs.get(key, 0)); b_sft.append(cs.get("sft", 0))
        a_dpo.append(cd.get(key, 0)); b_dpo.append(cd.get("dpo", 0))
    if names:
        import numpy as np
        x = np.arange(len(names))
        w = 0.35
        f, ax = plots.fig(7.2, 3.9)
        ax.bar(x - w/2, a_sft, w, color=plots.PALETTE[0], hatch=plots.HATCH[0], label="Method vs SFT, method")
        ax.bar(x + w/2, b_sft, w, color=plots.PALETTE[1], hatch=plots.HATCH[1], label="Method vs SFT, SFT")
        ax.set_xticks(x, names)
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        ax.set_ylabel("Grok wins on 15 held-out prompts")
        ax.legend(frameon=False, fontsize=7)
        plots.save(f, 29, "judge_vs_sft")
        print("wrote figures/ch29/judge_vs_sft.png")

        f, ax = plots.fig(7.2, 3.9)
        ax.bar(x - w/2, a_dpo, w, color=plots.PALETTE[0], hatch=plots.HATCH[0], label="Method vs DPO, method")
        ax.bar(x + w/2, b_dpo, w, color=plots.PALETTE[1], hatch=plots.HATCH[1], label="Method vs DPO, DPO")
        ax.set_xticks(x, names)
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        ax.set_ylabel("Grok wins on 15 held-out prompts")
        ax.legend(frameon=False, fontsize=7)
        plots.save(f, 29, "judge_vs_dpo")
        print("wrote figures/ch29/judge_vs_dpo.png")

# Pad probe: unpadded vs padded RM for the family.
pad_labs, pad_plain, pad_pad = [], [], []
for key, lab, _ in FAMILY:
    plain = v(R, "judge", "columns", key, "rm_mean")
    padded = v(R, "judge", "columns", f"padded_{key}", "rm_mean")
    if plain is None or padded is None:
        continue
    pad_labs.append(lab); pad_plain.append(plain); pad_pad.append(padded)
if pad_labs:
    import numpy as np
    x = np.arange(len(pad_labs))
    w = 0.35
    f, ax = plots.fig(7.2, 3.9)
    ax.bar(x - w/2, pad_plain, w, color=plots.PALETTE[0], hatch=plots.HATCH[0], label="Unpadded")
    ax.bar(x + w/2, pad_pad, w, color=plots.PALETTE[1], hatch=plots.HATCH[1], label="Padded to 80 words")
    ax.set_xticks(x, pad_labs)
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    ax.set_ylabel("Held-out mean reward-model score")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 29, "pad_probe")
    print("wrote figures/ch29/pad_probe.png")

# Try-its and the injected failure, with DPO and default SimPO as anchors.
try_rows = [
    ("DPO", dpo_rm, dpo_len, dpo_stop),
    ("SimPO", end_rm("simpo"), end_len("simpo"), end_stop("simpo")),
    ("SimPO, no length norm", end_rm("inject"), end_len("inject"), end_stop("inject")),
    ("IPO sequence", end_rm("try_ipo_seq"), end_len("try_ipo_seq"), end_stop("try_ipo_seq")),
    ("R-DPO, alpha 0.05", end_rm("try_rdpo_a05"), end_len("try_rdpo_a05"), end_stop("try_rdpo_a05")),
    ("KTO, lambda_u 2", end_rm("try_kto_lu2"), end_len("try_kto_lu2"), end_stop("try_kto_lu2")),
    ("KTO unpaired", end_rm("kto_unpaired"), end_len("kto_unpaired"), end_stop("kto_unpaired")),
    ("KTO imbalanced", end_rm("kto_imbalance"), end_len("kto_imbalance"), end_stop("kto_imbalance")),
]
try_rows = [t for t in try_rows if t[1] is not None]
if try_rows:
    t_labs, t_rm, t_len = [t[0] for t in try_rows], [t[1] for t in try_rows], [t[2] for t in try_rows]
    f, ax = plots.fig(7.2, 3.9)
    ax.bar(t_labs, t_rm, color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.set_ylabel("Held-out mean reward-model score")
    ax.tick_params(axis="x", labelrotation=25, labelsize=7)
    plots.save(f, 29, "try_its")
    print("wrote figures/ch29/try_its.png")
    f, ax = plots.fig(7.2, 3.9)
    ax.bar(t_labs, t_len, color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_ylabel("Held-out mean reply length, bytes")
    ax.tick_params(axis="x", labelrotation=25, labelsize=7)
    plots.save(f, 29, "try_its_len")
    print("wrote figures/ch29/try_its_len.png")

# Length against reward-model score, one point per named run including PPO.
pts = [("SFT", sft_len, sft_rm), ("DPO", dpo_len, dpo_rm), ("PPO", ppo_len, ppo_rm)]
for key, lab, src_key in FAMILY:
    if src_key:
        pts.append((lab, end_len(src_key), end_rm(src_key)))
if end_rm("inject") is not None:
    pts.append(("SimPO sum", end_len("inject"), end_rm("inject")))
pts = [(n, x, y) for n, x, y in pts if x is not None and y is not None]
if len(pts) >= 3:
    f, ax = plots.fig(6.4, 3.9)
    xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
    ax.scatter(xs, ys, c=plots.PALETTE[0], s=28, zorder=3)
    for n, x, y in pts:
        ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("Held-out mean reply length, bytes")
    ax.set_ylabel("Held-out mean reward-model score")
    plots.save(f, 29, "len_vs_rm")
    print("wrote figures/ch29/len_vs_rm.png")

# ----- printed blocks for {{out}} -----
def fmt_end(tag, key, src=None):
    rm, ln, st = end_rm(key, src=src), end_len(key, src=src), end_stop(key, src=src)
    if rm is None:
        return None
    return f"{tag}  rm {rm:.3f}  len {ln:.1f}B  stopped {st:.3f}"


print("== units ==")
u = v(R, "units") or {}
for line in (results().get("units") or {}).get("log", [])[:16]:
    print(line)

print("== bakeoff ==")
if dpo_rm is not None:
    print(f"dpo  rm {dpo_rm:.3f}  len {dpo_len:.1f}B  stopped {dpo_stop:.3f}")
if sft_rm is not None:
    print(f"sft  rm {sft_rm:.3f}  len {sft_len:.1f}B  stopped {sft_stop:.3f}")
if ppo_rm is not None:
    print(f"ppo  rm {ppo_rm:.3f}  len {ppo_len:.1f}B  stopped {ppo_stop:.3f}")
for key, lab, src_key in FAMILY:
    if src_key:
        line = fmt_end(key, src_key)
        if line:
            print(line)

print("== inject ==")
line = fmt_end("inject", "inject")
if line:
    print(line)
    print(f"inject start rm {v(R, 'inject', 'start_eval', 'rm_mean')}")

print("== unpaired ==")
for key in ("kto_unpaired", "kto_imbalance"):
    line = fmt_end(key, key)
    if line:
        print(line)
        print(f"{key} ups {v(R, key, 'n_up')}  downs {v(R, key, 'n_down')}")

print("== try_its ==")
for tag, key in (("ipo_seq", "try_ipo_seq"), ("rdpo_a05", "try_rdpo_a05"), ("kto_lu2", "try_kto_lu2")):
    line = fmt_end(tag, key)
    if line:
        print(line)

print("== judge ==")
for line in (results().get("judge") or {}).get("log", []):
    if line.startswith("judge "):
        print(line)

print("== scoreboard ==")
print(f"dpo rm {dpo_rm}  len {dpo_len}  stop {dpo_stop}")
print(f"judge cost ${v(R, 'judge', 'cost_usd')}  incremental ${v(R, 'judge', 'incremental_usd')}")
print("== report done ==")

# ----- scoreboard (caller must hold /tmp/book2-score.lock) -----
sb = scoreboard.Scoreboard()
# Re-read inside record() happens only in __init__; we constructed after the lock was taken.

def rec(metric, value, unit="", note=""):
    if value is None:
        return
    sb.record(29, metric, value, unit, note)


rec("sft_rm", sft_rm, "score", "Supervised start, re-scored")
rec("sft_len", sft_len, "bytes")
rec("sft_stop", sft_stop, "fraction")
rec("dpo_rm", dpo_rm, "score", "Chapter 28 default DPO, re-scored")
rec("dpo_len", dpo_len, "bytes")
rec("dpo_stop", dpo_stop, "fraction")
rec("ppo_rm", ppo_rm, "score", "Chapter 27 default PPO, re-scored")
rec("ppo_len", ppo_len, "bytes")
rec("ppo_stop", ppo_stop, "fraction")
for key, lab, src_key in FAMILY:
    if not src_key:
        continue
    rec(f"{key}_rm", end_rm(src_key), "score", lab)
    rec(f"{key}_len", end_len(src_key), "bytes")
    rec(f"{key}_stop", end_stop(src_key), "fraction")
    rec(f"{key}_seconds", v(R, src_key, "seconds"), "s")
rec("inject_rm", end_rm("inject"), "score", "SimPO without length normalisation")
rec("inject_len", end_len("inject"), "bytes")
rec("inject_stop", end_stop("inject"), "fraction")
rec("kto_unpaired_rm", end_rm("kto_unpaired"), "score")
rec("kto_unpaired_len", end_len("kto_unpaired"), "bytes")
rec("kto_unpaired_n_up", v(R, "kto_unpaired", "n_up"), "items")
rec("kto_unpaired_n_down", v(R, "kto_unpaired", "n_down"), "items")
rec("ipo_trl_diff", v(R, "units", "ipo_trl_diff"), "", "Ours vs TRL 1.18.0 IPO arm")
rec("kto_trl_diff", v(R, "units", "kto_trl_diff"), "", "Ours vs TRL 1.18.0 KTO arm")
rec("apo_trl_diff", v(R, "units", "apo_trl_diff"), "", "Ours vs TRL 1.18.0 APO-zero arm")
rec("judge_cost_usd", v(R, "judge", "cost_usd"), "USD", "full ch29 cache including seeded entries")
rec("judge_cost_incremental_usd", v(R, "judge", "incremental_usd"), "USD", "new hosted calls in this chapter")
# Representative judge splits
for key, lab, _ in FAMILY:
    if key in ("sft", "dpo"):
        continue
    pd = jpairs.get(f"{key}_vs_dpo") or {}
    counts = pd.get("counts") or {}
    rec(f"judge_{key}_vs_dpo_{key}", counts.get(key), "wins")
    rec(f"judge_{key}_vs_dpo_dpo", counts.get("dpo"), "wins")
print("scoreboard rows written")
