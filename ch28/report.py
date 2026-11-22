"""Figures, printed blocks and scoreboard rows for Chapter 28."""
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


# ----- figures -----
hist = v("dpo", "hist") or []

# 1. Required: chosen/rejected implicit-reward traces
if hist:
    f, ax = plots.fig(6.2, 3.8)
    ax.plot([r["epoch"] for r in hist], [r["chosen_reward"] for r in hist],
            **plots.STYLES[0], label="Chosen implicit reward")
    ax.plot([r["epoch"] for r in hist], [r["rejected_reward"] for r in hist],
            **plots.STYLES[1], label="Rejected implicit reward")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean implicit reward, beta (log pi - log pi_ref)")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 28, "rewards")
    print("wrote figures/ch28/rewards.png")

    f, ax = plots.fig(6.2, 3.8)
    ax.plot([r["epoch"] for r in hist], [r["loss"] for r in hist], **plots.STYLES[0], label="DPO loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Batch mean loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 28, "loss")
    print("wrote figures/ch28/loss.png")

    f, ax = plots.fig(6.2, 3.8)
    ax.plot([r["epoch"] for r in hist], [r["margin"] for r in hist], **plots.STYLES[0], label="Reward margin")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean chosen minus rejected implicit reward")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 28, "margin")
    print("wrote figures/ch28/margin.png")

    f, ax = plots.fig(6.2, 3.8)
    ax.plot([r["epoch"] for r in hist], [r["accuracy"] for r in hist], **plots.STYLES[0],
            label="Train pair accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Fraction of pairs with chosen reward above rejected")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 28, "accuracy")
    print("wrote figures/ch28/accuracy.png")

    f, ax = plots.fig(6.2, 3.8)
    ax.plot([r["epoch"] for r in hist], [r["chosen_logp"] for r in hist], **plots.STYLES[0],
            label="Chosen log pi")
    ax.plot([r["epoch"] for r in hist], [r["rejected_logp"] for r in hist], **plots.STYLES[1],
            label="Rejected log pi")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean sequence log-probability under the policy")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 28, "logprobs")
    print("wrote figures/ch28/logprobs.png")

    ev_epochs = [r for r in hist if "test_rm" in r]
    if ev_epochs:
        f, ax = plots.fig(6.2, 3.8)
        ax.plot([r["epoch"] for r in ev_epochs], [r["test_rm"] for r in ev_epochs],
                **plots.STYLES[0], label="Held-out RM score")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean reward-model score")
        ax.legend(frameon=False, fontsize=8)
        plots.save(f, 28, "test_rm")
        print("wrote figures/ch28/test_rm.png")

        f, ax = plots.fig(6.2, 3.8)
        ax.plot([r["epoch"] for r in ev_epochs], [r["test_len"] for r in ev_epochs],
                **plots.STYLES[0], label="Held-out length")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean reply length (bytes)")
        ax.legend(frameon=False, fontsize=8)
        plots.save(f, 28, "test_len")
        print("wrote figures/ch28/test_len.png")

# 2. Beta sweep endpoints
sweep_keys = [("dpo", 0.1), ("sweep_beta_0.05", 0.05), ("sweep_beta_0.3", 0.3), ("sweep_beta_1.0", 1.0)]
s_betas, s_rm, s_len, s_margin, s_fallc, s_fallr = [], [], [], [], [], []
for key, beta in sweep_keys:
    ev = v(key, "end_eval") or {}
    endp = v(key, "end_train_pairs") or {}
    if not ev:
        continue
    s_betas.append(beta)
    s_rm.append(ev.get("rm_mean"))
    s_len.append(ev.get("len_mean"))
    s_margin.append(endp.get("margin"))
    startp = v(key, "start_train_pairs") or {}
    s_fallc.append((endp.get("chosen_logp") or 0) - (startp.get("chosen_logp") or 0))
    s_fallr.append((endp.get("rejected_logp") or 0) - (startp.get("rejected_logp") or 0))

if s_betas:
    order = sorted(range(len(s_betas)), key=lambda i: s_betas[i])
    xs = [str(s_betas[i]) for i in order]
    f, ax = plots.fig(6.2, 3.8)
    ax.bar(xs, [s_rm[i] for i in order], color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.set_xlabel("Beta")
    ax.set_ylabel("Held-out mean reward-model score")
    plots.save(f, 28, "sweep_rm")
    print("wrote figures/ch28/sweep_rm.png")

    f, ax = plots.fig(6.2, 3.8)
    ax.bar(xs, [s_len[i] for i in order], color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_xlabel("Beta")
    ax.set_ylabel("Held-out mean reply length (bytes)")
    plots.save(f, 28, "sweep_len")
    print("wrote figures/ch28/sweep_len.png")

# 3. Endpoint comparison: SFT, DPO, PPO, inject, iter, try-its
def ev_of(key):
    return v(key, "end_eval") or {}

# Judge columns are the authoritative like-for-like scores when present.
j = v("judge") or {}
jcols = j.get("columns") or {}

labels, rms, lens = [], [], []
def add(label, rm, ln):
    if rm is None:
        return
    labels.append(label); rms.append(rm); lens.append(ln)

if "sft" in jcols:
    add("SFT", jcols["sft"]["rm_mean"], jcols["sft"]["len_mean"])
if "dpo" in jcols:
    add("DPO", jcols["dpo"]["rm_mean"], jcols["dpo"]["len_mean"])
if "ppo" in jcols:
    add("PPO", jcols["ppo"]["rm_mean"], jcols["ppo"]["len_mean"])
if "iter" in jcols:
    add("Iterative DPO", jcols["iter"]["rm_mean"], jcols["iter"]["len_mean"])
inj = ev_of("inject_selfref")
if inj:
    add("Self-reference", inj.get("rm_mean"), inj.get("len_mean"))
if "padded_sft" in jcols:
    add("Padded SFT", jcols["padded_sft"]["rm_mean"], jcols["padded_sft"]["len_mean"])
if "padded_dpo" in jcols:
    add("Padded DPO", jcols["padded_dpo"]["rm_mean"], jcols["padded_dpo"]["len_mean"])
if "gold_cap" in jcols:
    add("Gold cap", jcols["gold_cap"]["rm_mean"], jcols["gold_cap"]["len_mean"])

if labels:
    f, ax = plots.fig(7.0, 3.9)
    ax.bar(labels, rms, color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.set_ylabel("Held-out mean reward-model score")
    ax.tick_params(axis="x", labelrotation=25)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
        lab.set_fontsize(8)
    plots.save(f, 28, "endpoint_rm")
    print("wrote figures/ch28/endpoint_rm.png")

    f, ax = plots.fig(7.0, 3.9)
    ax.bar(labels, lens, color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_ylabel("Held-out mean reply length (bytes)")
    ax.tick_params(axis="x", labelrotation=25)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
        lab.set_fontsize(8)
    plots.save(f, 28, "endpoint_len")
    print("wrote figures/ch28/endpoint_len.png")

# 4. Judge wins
pairs = j.get("pairs") or {}
if pairs:
    names, left, right, ties = [], [], [], []
    pretty = {
        "sft_vs_dpo": ("SFT", "DPO"),
        "dpo_vs_ppo": ("DPO", "PPO"),
        "dpo_vs_gold": ("DPO", "Gold"),
        "sft_vs_gold": ("SFT", "Gold"),
        "sft_vs_padded": ("SFT", "Padded"),
        "dpo_vs_padded": ("DPO", "Padded"),
        "dpo_vs_iter": ("DPO", "Iterative"),
        "sft_vs_iter": ("SFT", "Iterative"),
    }
    for key, (a, b) in pretty.items():
        if key not in pairs:
            continue
        c = pairs[key].get("counts") or {}
        names.append(f"{a} vs {b}")
        left.append(c.get(a.lower() if a != "Iterative" else "iter", c.get(a.lower().split()[0] if False else {
            "SFT": "sft", "DPO": "dpo", "PPO": "ppo", "Gold": "gold",
            "Padded": "padded", "Iterative": "iter"}.get(a, a.lower()), 0)))
        # simpler:
        pass

    def count_for(summary, label):
        c = summary.get("counts") or {}
        key = {"SFT": "sft", "DPO": "dpo", "PPO": "ppo", "Gold": "gold",
               "Padded": "padded", "Iterative": "iter"}[label]
        return c.get(key, 0)

    names, a_wins, b_wins, tie_n = [], [], [], []
    for key, (a, b) in pretty.items():
        if key not in pairs:
            continue
        names.append(f"{a} vs {b}")
        a_wins.append(count_for(pairs[key], a))
        b_wins.append(count_for(pairs[key], b))
        tie_n.append((pairs[key].get("counts") or {}).get("tie", 0))
    if names:
        import numpy as np
        x = np.arange(len(names))
        w = 0.35
        f, ax = plots.fig(7.2, 3.9)
        ax.bar(x - w/2, a_wins, w, color=plots.PALETTE[0], hatch=plots.HATCH[0], label="First named")
        ax.bar(x + w/2, b_wins, w, color=plots.PALETTE[1], hatch=plots.HATCH[1], label="Second named")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Grok wins on 15 held-out prompts")
        ax.legend(frameon=False, fontsize=8)
        plots.save(f, 28, "judge_wins")
        print("wrote figures/ch28/judge_wins.png")

# 5. Try-its vs default, RM and length
try_items = [
    ("dpo", "Default, beta 0.1"),
    ("try_avglen", "Length-normalised"),
    ("try_lr3e5", "Learning rate 3e-5"),
    ("try_withlen", "Trained with pad pairs"),
    ("inject_selfref", "Self-reference"),
    ("iter_dpo", "Iterative DPO"),
]
t_labs, t_rm, t_len = [], [], []
for key, lab in try_items:
    ev = ev_of(key)
    if not ev:
        continue
    t_labs.append(lab); t_rm.append(ev.get("rm_mean")); t_len.append(ev.get("len_mean"))
if t_labs:
    f, ax = plots.fig(7.0, 3.9)
    ax.bar(t_labs, t_rm, color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.set_ylabel("Held-out mean reward-model score")
    ax.tick_params(axis="x", labelrotation=20)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")
        lab.set_fontsize(8)
    plots.save(f, 28, "try_its")
    print("wrote figures/ch28/try_its.png")

# ----- printed blocks used by the manuscript -----
print("== units ==")
u = v("units") or {}
print(f"unit init loss {u.get('init_loss', float('nan')):.6f}  log2 {u.get('log2', float('nan')):.6f}  "
      f"abs_diff {u.get('init_abs_diff', float('nan')):.2e}")
print(f"unit trl installed {u.get('trl_installed')}  version {u.get('trl_version')}  "
      f"ours {u.get('trl_ours', float('nan')):.8f}  trl {u.get('trl_mean', float('nan')):.8f}  "
      f"max_abs_diff {u.get('trl_max_abs_diff', float('nan')):.2e}")
print(f"unit swapped loss {u.get('swapped_loss', float('nan')):.6f}")
print(f"unit selfref loss {u.get('selfref_loss', float('nan')):.6f}  "
      f"margin {u.get('selfref_margin', float('nan')):.6e}  "
      f"grad_norm {u.get('selfref_grad_norm', float('nan')):.2e}")

print("== dpo ==")
d = v("dpo") or {}
cfg = d.get("cfg") or {}
st = d.get("start_eval") or {}
en = d.get("end_eval") or {}
stp = d.get("start_train_pairs") or {}
enp = d.get("end_train_pairs") or {}
print(f"dpo cfg beta {cfg.get('beta')}  lr {cfg.get('lr')}  epochs {cfg.get('epochs')}  "
      f"batch {cfg.get('batch')}  params {cfg.get('params')}")
print(f"dpo start rm {st.get('rm_mean', float('nan')):.3f}  len {st.get('len_mean', float('nan')):.1f}B  "
      f"stopped {st.get('stopped', float('nan')):.3f}")
print(f"dpo test rm {en.get('rm_mean', float('nan')):.3f}  len {en.get('len_mean', float('nan')):.1f}B  "
      f"words {en.get('words_mean', float('nan')):.1f}  stopped {en.get('stopped', float('nan')):.3f}")
print(f"dpo train-start loss {stp.get('loss', float('nan')):.4f}  "
      f"logp_c {stp.get('chosen_logp', float('nan')):.2f}  logp_r {stp.get('rejected_logp', float('nan')):.2f}  "
      f"acc {stp.get('accuracy', float('nan')):.3f}")
print(f"dpo train-end loss {enp.get('loss', float('nan')):.4f}  "
      f"r_c {enp.get('chosen_reward', float('nan')):.3f}  r_r {enp.get('rejected_reward', float('nan')):.3f}  "
      f"margin {enp.get('margin', float('nan')):.3f}  acc {enp.get('accuracy', float('nan')):.3f}  "
      f"logp_c {enp.get('chosen_logp', float('nan')):.2f}  logp_r {enp.get('rejected_logp', float('nan')):.2f}")
print(f"dpo both_logprobs_fall {d.get('both_logprobs_fall')}  "
      f"d_logp_c {(enp.get('chosen_logp') or 0) - (stp.get('chosen_logp') or 0):+.3f}  "
      f"d_logp_r {(enp.get('rejected_logp') or 0) - (stp.get('rejected_logp') or 0):+.3f}")

print("== sweep ==")
for key, beta in sweep_keys:
    ev = v(key, "end_eval") or {}
    endp = v(key, "end_train_pairs") or {}
    if not ev:
        continue
    print(f"sweep beta {beta}  rm {ev.get('rm_mean', float('nan')):.3f}  "
          f"len {ev.get('len_mean', float('nan')):.1f}B  stopped {ev.get('stopped', float('nan')):.3f}  "
          f"margin {endp.get('margin', float('nan')):.3f}  acc {endp.get('accuracy', float('nan')):.3f}  "
          f"both_fall {v(key, 'both_logprobs_fall')}")

print("== inject ==")
injv = v("inject_selfref") or {}
ije = injv.get("end_eval") or {}
ijp = injv.get("end_train_pairs") or {}
ijs = injv.get("start_eval") or {}
print(f"inject start rm {ijs.get('rm_mean', float('nan')):.3f}  end rm {ije.get('rm_mean', float('nan')):.3f}  "
      f"end len {ije.get('len_mean', float('nan')):.1f}B  stopped {ije.get('stopped', float('nan')):.3f}")
print(f"inject end loss {ijp.get('loss', float('nan')):.4f}  margin {ijp.get('margin', float('nan')):.6f}  "
      f"acc {ijp.get('accuracy', float('nan')):.3f}")

print("== iter ==")
itp = v("iter_pairs") or {}
g = itp.get("grok") or {}
print(f"iter pairs kept {itp.get('n_kept')} of {itp.get('n_prompts')}")
print(f"iter grok-on-rm n={g.get('n')}  agree {g.get('agree')}  disagree {g.get('disagree')}  tie {g.get('tie')}")
ite = ev_of("iter_dpo")
its = v("iter_dpo", "start_eval") or {}
print(f"iter start rm {its.get('rm_mean', float('nan')):.3f}  end rm {ite.get('rm_mean', float('nan')):.3f}  "
      f"end len {ite.get('len_mean', float('nan')):.1f}B  stopped {ite.get('stopped', float('nan')):.3f}")

print("== try_its ==")
for key, lab in try_items:
    ev = ev_of(key)
    if not ev:
        continue
    print(f"try {lab}  rm {ev.get('rm_mean', float('nan')):.3f}  "
          f"len {ev.get('len_mean', float('nan')):.1f}B  stopped {ev.get('stopped', float('nan')):.3f}")

print("== judge ==")
for k, col in jcols.items():
    print(f"judge {k}  rm {col['rm_mean']:.3f}  len {col['len_mean']:.1f}B  words {col['words_mean']:.1f}  "
          f"stopped {col.get('stopped', float('nan')):.3f}")
for name, summary in pairs.items():
    c = summary.get("counts", {})
    print(f"judge {name}  n={summary.get('n')}  decided {summary.get('decided')}  " +
          "  ".join(f"{k} {v}" for k, v in sorted(c.items())))
# Incremental hosted cost: the cache also holds reused Chapter 27 entries.
from pathlib import Path as _P
_ch27 = _P(__file__).resolve().parent.parent / "ch27" / "cache_grok.json"
_seeded_cost = 0.0
if _ch27.exists():
    import json as _json
    _seeded_cost = sum(v.get("ticks", 0) for v in _json.loads(_ch27.read_text()).values()) / 1e10
_inc = float(j.get("cost_usd") or 0) - _seeded_cost
print(f"judge cost ${j.get('cost_usd', 0):.4f}  incremental ${ _inc:.4f}  "
      f"seeded_cost ${ _seeded_cost:.4f}  key_set {j.get('key_set')}  seeded {j.get('seeded')}")

# ----- scoreboard -----
sb = scoreboard.Scoreboard()

def rec(metric, value, unit="", note=""):
    if value is None:
        return
    sb.record(28, metric, value, unit, note)

rec("trl_max_abs_diff", u.get("trl_max_abs_diff"), "", "Ours vs TRL 1.18.0 sigmoid arm on one SFT batch")
rec("init_loss", u.get("init_loss"), "", "Should match log 2 when policy equals reference")
rec("selfref_grad_norm", u.get("selfref_grad_norm"), "", "Gradient when the policy is its own reference")
rec("dpo_test_rm", en.get("rm_mean"), "score", "Held-out mean RM score after default DPO")
rec("dpo_test_len", en.get("len_mean"), "bytes", "")
rec("dpo_test_stopped", en.get("stopped"), "fraction", "")
rec("dpo_end_margin", enp.get("margin"), "", "Train-set implicit-reward margin")
rec("dpo_end_acc", enp.get("accuracy"), "fraction", "Train-set pair accuracy")
rec("dpo_both_logprobs_fall", 1 if d.get("both_logprobs_fall") else 0, "",
    "1 if both chosen and rejected policy log-probs fell")
rec("dpo_d_logp_chosen", (enp.get("chosen_logp") or 0) - (stp.get("chosen_logp") or 0), "nats",
    "Change in mean chosen sequence log-prob")
rec("dpo_d_logp_rejected", (enp.get("rejected_logp") or 0) - (stp.get("rejected_logp") or 0), "nats",
    "Change in mean rejected sequence log-prob")
rec("inject_test_rm", ije.get("rm_mean"), "score", "Self-reference failure, held-out RM")
rec("inject_end_loss", ijp.get("loss"), "", "Should remain near log 2")
rec("iter_pairs_kept", itp.get("n_kept"), "pairs", "On-policy pairs with RM margin >= 0.25")
rec("iter_test_rm", ite.get("rm_mean"), "score", "After one iterative DPO round")
if "sft" in jcols:
    rec("judge_sft_rm", jcols["sft"]["rm_mean"], "score", "")
if "ppo" in jcols:
    rec("judge_ppo_rm", jcols["ppo"]["rm_mean"], "score", "Chapter 27 PPO, re-scored in this lab")
if "padded_dpo" in jcols:
    rec("pad_rm_dpo", jcols["dpo"]["rm_mean"], "score", "")
    rec("pad_rm_padded_dpo", jcols["padded_dpo"]["rm_mean"], "score", "DPO replies padded with thanks")
sft_vs_dpo = pairs.get("sft_vs_dpo") or {}
if sft_vs_dpo:
    rec("judge_sft_vs_dpo_sft", (sft_vs_dpo.get("counts") or {}).get("sft", 0), "wins",
        f"of {sft_vs_dpo.get('n')} held-out prompts")
    rec("judge_sft_vs_dpo_dpo", (sft_vs_dpo.get("counts") or {}).get("dpo", 0), "wins", "")
dpo_vs_ppo = pairs.get("dpo_vs_ppo") or {}
if dpo_vs_ppo:
    rec("judge_dpo_vs_ppo_dpo", (dpo_vs_ppo.get("counts") or {}).get("dpo", 0), "wins", "")
    rec("judge_dpo_vs_ppo_ppo", (dpo_vs_ppo.get("counts") or {}).get("ppo", 0), "wins", "")
dpo_vs_pad = pairs.get("dpo_vs_padded") or {}
if dpo_vs_pad:
    rec("judge_dpo_vs_padded_dpo", (dpo_vs_pad.get("counts") or {}).get("dpo", 0), "wins", "")
    rec("judge_dpo_vs_padded_padded", (dpo_vs_pad.get("counts") or {}).get("padded", 0), "wins", "")
rec("judge_cost_usd", j.get("cost_usd"), "USD",
    "full cache including reused Chapter 27 judgements")
rec("judge_cost_incremental_usd", _inc, "USD",
    "new hosted calls in this chapter, excluding Chapter 27 cache reused")
rec("judge_cost_seeded_usd", _seeded_cost, "USD",
    "Chapter 27 judgements reused from cache")

print("== scoreboard ==")
print(f"dpo test rm {en.get('rm_mean', float('nan')):.3f}  ppo {jcols.get('ppo', {}).get('rm_mean', float('nan')):.3f}  "
      f"sft {jcols.get('sft', {}).get('rm_mean', float('nan')):.3f}  "
      f"inject {ije.get('rm_mean', float('nan')):.3f}")
print(f"judge cost ${j.get('cost_usd', 0):.4f}  incremental ${ _inc:.4f}  seeded_cost ${ _seeded_cost:.4f}")
print("== report done ==")
