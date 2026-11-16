"""Figures, printed blocks and scoreboard rows for Chapter 27."""
import numpy as np
from kiln import plots, scoreboard
from common import results

R = results()


def unwrap(cur):
    if isinstance(cur, dict) and "value" in cur and set(cur) <= {"log", "value"}:
        return cur["value"]
    return cur

def v(*keys, default=None):
    cur = R
    for k in keys:
        cur = unwrap(cur)
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return unwrap(cur)


def last(hist, key, default=None):
    if not hist:
        return default
    for row in reversed(hist):
        if key in row:
            return row[key]
    return default


def series(hist, key):
    xs, ys = [], []
    for row in hist or []:
        if key in row:
            xs.append(row["iter"] if "iter" in row else row.get("step", len(xs) + 1))
            ys.append(row[key])
    return xs, ys


# ----- figures -----
# 1. SFT learning curve
hist = v("sft", "hist") or []
if hist:
    f, ax = plots.fig(6, 3.6)
    ax.plot(*series(hist, "loss")[:2] and ( [h["step"] for h in hist], [h["loss"] for h in hist] ),
            **plots.STYLES[0], label="SFT loss")
    ax.set_xlabel("SFT step")
    ax.set_ylabel("Reply-token loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 27, "sft_loss")
    print("wrote figures/ch27/sft_loss.png")

    f, ax = plots.fig(6, 3.6)
    ax.plot([h["step"] for h in hist], [h["test_rm"] for h in hist], **plots.STYLES[0],
            label="Held-out RM score")
    ax.set_xlabel("SFT step")
    ax.set_ylabel("Mean reward-model score")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 27, "sft_rm")
    print("wrote figures/ch27/sft_rm.png")

# 2. Required: clip fraction and KL traces for the main run and the unregularised sweep
f, ax = plots.fig(6.2, 3.8)
for i, (key, label) in enumerate((
    ("ppo", "PPO, clip 0.2, KL 0.05"),
    ("sweep_no_clip_no_kl", "No clip, no KL"),
    ("sweep_no_clip", "No clip, KL 0.05"),
    ("inject_ref_old", "Ratio vs reference"),
)):
    h = v(key, "hist") or []
    if not h:
        continue
    st = plots.STYLES[i % len(plots.STYLES)]
    ax.plot([r["iter"] for r in h], [r["clip_frac"] for r in h], **st, label=label)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Clip fraction")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 27, "clip_frac")
print("wrote figures/ch27/clip_frac.png")

f, ax = plots.fig(6.2, 3.8)
for i, (key, label) in enumerate((
    ("ppo", "PPO, clip 0.2, KL 0.05"),
    ("sweep_no_clip_no_kl", "No clip, no KL"),
    ("sweep_no_kl", "Clip 0.2, no KL"),
    ("inject_ref_old", "Ratio vs reference"),
)):
    h = v(key, "hist") or []
    if not h:
        continue
    st = plots.STYLES[i % len(plots.STYLES)]
    ax.plot([r["iter"] for r in h], [r["kl"] for r in h], **st, label=label)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Mean per-sequence KL to the SFT reference")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 27, "kl_trace")
print("wrote figures/ch27/kl_trace.png")

# Combined two-panel-ish is two files; also a raw-reward trace
f, ax = plots.fig(6.2, 3.8)
for i, (key, label) in enumerate((
    ("ppo", "PPO, clip 0.2, KL 0.05"),
    ("sweep_no_clip_no_kl", "No clip, no KL"),
    ("sweep_no_kl", "Clip 0.2, no KL"),
    ("sweep_no_clip", "No clip, KL 0.05"),
)):
    h = v(key, "hist") or []
    if not h:
        continue
    st = plots.STYLES[i % len(plots.STYLES)]
    ax.plot([r["iter"] for r in h], [r["raw_reward"] for r in h], **st, label=label)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Mean raw reward-model score (training rollouts)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 27, "raw_reward")
print("wrote figures/ch27/raw_reward.png")

f, ax = plots.fig(6.2, 3.8)
for i, (key, label) in enumerate((
    ("ppo", "PPO, clip 0.2, KL 0.05"),
    ("sweep_no_clip_no_kl", "No clip, no KL"),
    ("inject_ref_old", "Ratio vs reference"),
    ("inject_new_old", "Ratio identically 1"),
)):
    h = v(key, "hist") or []
    if not h:
        continue
    xs = [r["iter"] for r in h if "test_rm" in r]
    ys = [r["test_rm"] for r in h if "test_rm" in r]
    if xs:
        ax.plot(xs, ys, **plots.STYLES[i % len(plots.STYLES)], label=label)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Held-out mean reward-model score")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 27, "test_rm")
print("wrote figures/ch27/test_rm.png")

f, ax = plots.fig(6.2, 3.8)
for i, (key, label) in enumerate((
    ("ppo", "PPO, clip 0.2, KL 0.05"),
    ("sweep_no_clip_no_kl", "No clip, no KL"),
    ("sweep_no_kl", "Clip 0.2, no KL"),
)):
    h = v(key, "hist") or []
    if not h:
        continue
    xs = [r["iter"] for r in h if "test_len" in r]
    ys = [r["test_len"] for r in h if "test_len" in r]
    if xs:
        ax.plot(xs, ys, **plots.STYLES[i % len(plots.STYLES)], label=label)
ax.set_xlabel("PPO iteration")
ax.set_ylabel("Held-out mean reply length (bytes)")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 27, "test_len")
print("wrote figures/ch27/test_len.png")

f, ax = plots.fig(6.2, 3.8)
h = v("ppo", "hist") or []
if h:
    ax.plot([r["iter"] for r in h], [r["value_loss"] for r in h], **plots.STYLES[0], label="Value loss")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Value loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 27, "value_loss")
    print("wrote figures/ch27/value_loss.png")

# Memory layout
mem = v("ppo", "memory_shared") or {}
mem2 = v("ppo", "memory_separate") or {}
if mem:
    f, ax = plots.fig(6.2, 3.8)
    roles = ["actor", "critic", "reference", "reward"]
    shared = [mem[k] / 1e6 for k in roles]
    separate = [mem2.get(k, mem[k]) / 1e6 for k in roles]
    x = np.arange(len(roles)); w = 0.35
    ax.bar(x - w/2, shared, w, label="This lab (shared trunk)", color=plots.PALETTE[0],
           hatch=plots.HATCH[0], edgecolor="0.2")
    ax.bar(x + w/2, separate, w, label="Separate critic body", color=plots.PALETTE[1],
           hatch=plots.HATCH[1], edgecolor="0.2")
    ax.set_xticks(x, ["Actor", "Critic", "Reference", "Reward model"])
    ax.set_ylabel("Weight memory (MB, fp32)")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 27, "memory")
    print("wrote figures/ch27/memory.png")

# End-point comparison bars
def endpoint(key, field, fallback=0.0):
    ev = v(key, "test") or {}
    return ev.get(field, fallback)

names = [("sft", "SFT start"), ("ppo", "PPO"), ("sweep_no_kl", "No KL"),
         ("sweep_no_clip", "No clip"), ("sweep_no_clip_no_kl", "No clip, no KL"),
         ("inject_ref_old", "Ratio vs ref")]
present = [(k, lab) for k, lab in names if v(k, "test") or (k == "sft" and v("sft", "sft_test"))]
# SFT lives under sft.sft_test
def test_of(key, field):
    if key == "sft":
        return (v("sft", "sft_test") or {}).get(field, 0.0)
    return (v(key, "test") or {}).get(field, 0.0)

if present:
    f, ax = plots.fig(6.4, 3.8)
    xs = np.arange(len(present))
    vals = [test_of(k, "rm_mean") for k, _ in present]
    ax.bar(xs, vals, color=plots.PALETTE[0], hatch=plots.HATCH[0], edgecolor="0.2")
    ax.set_xticks(xs, [lab for _, lab in present], rotation=20, ha="right")
    ax.set_ylabel("Held-out mean RM score")
    plots.save(f, 27, "endpoint_rm")
    print("wrote figures/ch27/endpoint_rm.png")

    f, ax = plots.fig(6.4, 3.8)
    vals = [test_of(k, "len_mean") for k, _ in present]
    ax.bar(xs, vals, color=plots.PALETTE[1], hatch=plots.HATCH[1], edgecolor="0.2")
    ax.set_xticks(xs, [lab for _, lab in present], rotation=20, ha="right")
    ax.set_ylabel("Held-out mean reply length (bytes)")
    plots.save(f, 27, "endpoint_len")
    print("wrote figures/ch27/endpoint_len.png")

# Judge win rates
pairs = v("judge", "pairs") or {}
if pairs:
    f, ax = plots.fig(6.4, 3.8)
    labels, lefts, rights, ties = [], [], [], []
    for name, summary in pairs.items():
        counts = summary.get("counts", {})
        keys = [k for k in counts if k != "tie"]
        if len(keys) < 2:
            continue
        a, b = keys[0], keys[1]
        n = max(summary.get("n", 1), 1)
        labels.append(name.replace("_", " "))
        lefts.append(counts.get(a, 0) / n)
        rights.append(counts.get(b, 0) / n)
        ties.append(counts.get("tie", 0) / n)
    x = np.arange(len(labels)); w = 0.25
    ax.bar(x - w, lefts, w, label="First named", color=plots.PALETTE[0], hatch=plots.HATCH[0], edgecolor="0.2")
    ax.bar(x, rights, w, label="Second named", color=plots.PALETTE[1], hatch=plots.HATCH[1], edgecolor="0.2")
    ax.bar(x + w, ties, w, label="Tie", color=plots.PALETTE[2], hatch=plots.HATCH[2], edgecolor="0.2")
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylabel("Fraction of held-out prompts")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 27, "judge_wins")
    print("wrote figures/ch27/judge_wins.png")

# Judge / RM comparison on SFT vs padded
cols = v("judge", "columns") or {}
if cols:
    f, ax = plots.fig(6.2, 3.8)
    order = [k for k in ("sft", "ppo", "no_clip_no_kl", "padded_sft", "gold_cap") if k in cols]
    xs = np.arange(len(order))
    ax.bar(xs, [cols[k]["rm_mean"] for k in order], color=plots.PALETTE[0],
           hatch=plots.HATCH[0], edgecolor="0.2")
    ax.set_xticks(xs, [k.replace("_", " ") for k in order], rotation=15, ha="right")
    ax.set_ylabel("Mean reward-model score")
    plots.save(f, 27, "judge_rm")
    print("wrote figures/ch27/judge_rm.png")

# Try-its comparison
f, ax = plots.fig(6.2, 3.8)
tries = [("ppo", "Default"), ("try_no_norm", "No adv. norm"),
         ("try_epochs4", "Four epochs"), ("try_beta02", "Beta 0.20")]
tries = [(k, lab) for k, lab in tries if v(k, "test") or k == "ppo"]
if tries:
    xs = np.arange(len(tries))
    ax.bar(xs - 0.2, [test_of(k, "rm_mean") for k, _ in tries], 0.4,
           label="Held-out RM score", color=plots.PALETTE[0], hatch=plots.HATCH[0], edgecolor="0.2")
    ax2 = ax.twinx()
    ax2.bar(xs + 0.2, [test_of(k, "len_mean") for k, _ in tries], 0.4,
            label="Length (bytes)", color=plots.PALETTE[1], hatch=plots.HATCH[1], edgecolor="0.2")
    ax.set_xticks(xs, [lab for _, lab in tries])
    ax.set_ylabel("Held-out mean RM score")
    ax2.set_ylabel("Held-out mean length (bytes)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    plots.save(f, 27, "try_its")
    print("wrote figures/ch27/try_its.png")

# ----- printed blocks -----
print("== unit ==")
u = v("unit") or {}
for k, val in u.items():
    if isinstance(val, float):
        print(f"unit {k} {val:.6f}")
    else:
        print(f"unit {k} {val}")

print("== sft ==")
s = v("sft") or {}
st, te = s.get("sft_train") or {}, s.get("sft_test") or {}
ini = s.get("init_test") or {}
scratch = (v("sft_scratch") or {}).get("sft_test") or {}
print(f"sft params {s.get('params')}  steps {s.get('steps')}  train {s.get('n_train')}  test {s.get('n_test')}  "
      f"start {s.get('start')}  best_step {s.get('best_step')}  best_nll {s.get('best_nll')}")
print(f"scratch test rm {scratch.get('rm_mean', float('nan')):.3f}  len {scratch.get('len_mean', float('nan')):.1f}B  "
      f"stopped {scratch.get('stopped', float('nan')):.3f}")
print(f"sft init test rm {ini.get('rm_mean', float('nan')):.3f}  len {ini.get('len_mean', float('nan')):.1f}B")
print(f"sft train rm {st.get('rm_mean', float('nan')):.3f}  len {st.get('len_mean', float('nan')):.1f}B  stopped {st.get('stopped', float('nan')):.3f}")
print(f"sft test  rm {te.get('rm_mean', float('nan')):.3f}  gold-rm {te.get('rm_gold', float('nan')):.3f}  "
      f"gold-full {te.get('rm_gold_full', float('nan')):.3f}  "
      f"len {te.get('len_mean', float('nan')):.1f}B  words {te.get('words_mean', float('nan')):.1f}  "
      f"repeat {te.get('repeat_mean', float('nan')):.3f}  "
      f"stopped {te.get('stopped', float('nan')):.3f}  empty {te.get('empty', float('nan')):.3f}  "
      f"nll {s.get('test_nll', float('nan')):.3f}")

print("== memory ==")
print(f"actor params {v('ppo','params_actor')}  critic head {v('ppo','params_critic')}  "
      f"rm {v('ppo','params_rm')}")
if mem:
    print(f"shared-trunk bytes  actor {mem['actor']}  critic {mem['critic']}  "
          f"ref {mem['reference']}  reward {mem['reward']}  total {mem['total']}")
if mem2:
    print(f"separate-critic bytes total {mem2['total']}")

print("== ppo ==")
p = v("ppo") or {}
pt, ph = p.get("test") or {}, p.get("hist") or []
print(f"ppo iters { (p.get('cfg') or {}).get('iters') }  clip {(p.get('cfg') or {}).get('clip_eps')}  "
      f"beta {(p.get('cfg') or {}).get('beta')}  lr {(p.get('cfg') or {}).get('lr')}")
print(f"ppo test rm {pt.get('rm_mean', float('nan')):.3f}  len {pt.get('len_mean', float('nan')):.1f}B  "
      f"words {pt.get('words_mean', float('nan')):.1f}  stopped {pt.get('stopped', float('nan')):.3f}")
if ph:
    print(f"ppo last raw {ph[-1]['raw_reward']:.3f}  shaped {ph[-1]['reward']:.3f}  "
          f"kl {ph[-1]['kl']:.3f}  clip {ph[-1]['clip_frac']:.3f}  vloss {ph[-1]['value_loss']:.3f}")

print("== sweep ==")
for key in ("sweep_no_clip", "sweep_no_kl", "sweep_no_clip_no_kl"):
    ev, h = v(key, "test") or {}, v(key, "hist") or []
    if not ev:
        print(f"{key} missing")
        continue
    print(f"{key} test rm {ev['rm_mean']:.3f}  len {ev['len_mean']:.1f}B  "
          f"stopped {ev['stopped']:.3f}  last kl {h[-1]['kl']:.3f}  last clip {h[-1]['clip_frac']:.3f}")

print("== inject ==")
for key in ("inject_ref_old", "inject_new_old"):
    ev, h = v(key, "test") or {}, v(key, "hist") or []
    if not ev:
        print(f"{key} missing")
        continue
    print(f"{key} test rm {ev['rm_mean']:.3f}  len {ev['len_mean']:.1f}B  "
          f"last kl {h[-1]['kl']:.3f}  last clip {h[-1]['clip_frac']:.3f}  "
          f"last raw {h[-1]['raw_reward']:.3f}")

print("== try_its ==")
for key in ("try_no_norm", "try_epochs4", "try_beta02"):
    ev, h = v(key, "test") or {}, v(key, "hist") or []
    if not ev:
        print(f"{key} missing")
        continue
    print(f"{key} test rm {ev['rm_mean']:.3f}  len {ev['len_mean']:.1f}B  "
          f"last kl {h[-1]['kl']:.3f}  last clip {h[-1]['clip_frac']:.3f}")

print("== judge ==")
j = v("judge") or {}
for k, col in (j.get("columns") or {}).items():
    print(f"judge {k}  rm {col['rm_mean']:.3f}  len {col['len_mean']:.1f}B  words {col['words_mean']:.1f}")
for name, summary in (j.get("pairs") or {}).items():
    c = summary.get("counts", {})
    print(f"judge {name}  n={summary.get('n')}  decided {summary.get('decided')}  " +
          "  ".join(f"{k} {v}" for k, v in sorted(c.items())))
print(f"judge cost ${j.get('cost_usd', 0):.4f}  key_set {j.get('key_set')}")

# ----- scoreboard -----
sb = scoreboard.Scoreboard()

def rec(metric, value, unit="", note=""):
    if value is None:
        return
    sb.record(27, metric, value, unit, note)

rec("sft_params", s.get("params"), "params", "Tone SFT Wren, four layers, width 128, started from the clerk")
rec("sft_best_step", s.get("best_step"), "step", "Selected by usable generation plus test NLL")
rec("sft_test_rm", te.get("rm_mean"), "score", "Held-out mean RM score after SFT")
rec("sft_test_len", te.get("len_mean"), "bytes", "")
rec("sft_test_stopped", te.get("stopped"), "fraction", "")
rec("scratch_test_rm", scratch.get("rm_mean"), "score", "Random-init SFT collapse")
rec("ppo_test_rm", pt.get("rm_mean"), "score", "Held-out mean RM score after PPO")
rec("ppo_test_len", pt.get("len_mean"), "bytes", "")
rec("ppo_last_kl", ph[-1]["kl"] if ph else None, "nats", "Mean per-sequence KL to SFT on the last training batch")
rec("ppo_last_clip", ph[-1]["clip_frac"] if ph else None, "fraction", "")
wild = v("sweep_no_clip_no_kl", "test") or {}
rec("unreg_test_rm", wild.get("rm_mean"), "score", "No clip and no KL")
rec("unreg_test_len", wild.get("len_mean"), "bytes", "")
inj = v("inject_ref_old", "test") or {}
rec("inject_ref_test_rm", inj.get("rm_mean"), "score", "PPO ratio computed against the reference")
rec("inject_ref_test_len", inj.get("len_mean"), "bytes", "")
jcols = j.get("columns") or {}
if "padded_sft" in jcols and "sft" in jcols:
    rec("pad_rm_sft", jcols["sft"]["rm_mean"], "score", "")
    rec("pad_rm_padded", jcols["padded_sft"]["rm_mean"], "score", "SFT replies padded with thanks")
sft_vs_pad = (j.get("pairs") or {}).get("sft_vs_padded") or {}
if sft_vs_pad:
    rec("judge_sft_vs_padded_sft", (sft_vs_pad.get("counts") or {}).get("sft", 0), "wins",
        f"of {sft_vs_pad.get('n')} held-out prompts")
    rec("judge_sft_vs_padded_padded", (sft_vs_pad.get("counts") or {}).get("padded", 0), "wins", "")
sft_vs_ppo = (j.get("pairs") or {}).get("sft_vs_ppo") or {}
if sft_vs_ppo:
    rec("judge_sft_vs_ppo_sft", (sft_vs_ppo.get("counts") or {}).get("sft", 0), "wins", "")
    rec("judge_sft_vs_ppo_ppo", (sft_vs_ppo.get("counts") or {}).get("ppo", 0), "wins", "")
rec("judge_cost_usd", j.get("cost_usd"), "USD",
    "hosted pairwise judge cost; 0 if every call was a cache hit or a local fallback")
if mem:
    rec("memory_shared_bytes", mem["total"], "bytes", "fp32 weights of actor, critic head, reference, reward")
    rec("memory_separate_bytes", mem2.get("total"), "bytes", "same four roles with a full critic body")

print("== scoreboard ==")
print(f"sft test rm {te.get('rm_mean', float('nan')):.3f}  ppo test rm {pt.get('rm_mean', float('nan')):.3f}  "
      f"unreg {wild.get('rm_mean', float('nan')):.3f}")
print(f"sft len {te.get('len_mean', float('nan')):.1f}  ppo len {pt.get('len_mean', float('nan')):.1f}  "
      f"unreg {wild.get('len_mean', float('nan')):.1f}")
print(f"judge cost ${j.get('cost_usd', 0):.4f}")
print("== report done ==")
