"""Compare every Chapter 17 run, draw the figures, and record the scoreboard."""
from common import *
import math
import numpy as np
from kiln import plots
from kiln.scoreboard import Scoreboard

R = results()


def val(key, *path, default=None):
    cur = R.get(key, {}).get("value")
    if cur is None:
        return default
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


def layer_rms(groups):
    """Pool attn/mlp/norm into one RMS per block, plus embed, final_norm, lm_head."""
    out = {}
    for label, keys in (
        [("embed", ["embed"]), ("lm_head", ["lm_head"]), ("final_norm", ["final_norm"])]
        + [(f"L{i}", [f"L{i}_attn", f"L{i}_mlp", f"L{i}_norm"]) for i in range(6)]
    ):
        ssq = n = 0
        for k in keys:
            if k in groups:
                ssq += groups[k]["l2"] ** 2
                n += groups[k]["n"]
        out[label] = math.sqrt(ssq / max(n, 1)) if n else 0.0
    return out


ORDER = ["embed"] + [f"L{i}" for i in range(6)] + ["final_norm", "lm_head"]

print("== compare ==")
hdr = f"{'run':22s} {'all':>6s} {'fmt':>6s} {'d_loss':>8s} {'choice':>6s} {'bleed':>6s} {'kl_s':>8s} {'kl_g':>8s}"
print(hdr)
rows = [
    ("base", "base"),
    ("full SFT, 60 steps", "sft_curve"),
    ("LoRA r=16", "lora"),
    ("top 2 blocks only", "top2"),
    ("seed, 16 steps", "seed16"),
    ("gold SFT continued", "sft_rest"),
    ("on-policy continued", "onpolicy_rest"),
    ("on-policy RFT", "onpolicy_rft"),
    ("SFT + honest replay", "replay_mix"),
]
for lab, k in rows:
    if k not in R:
        continue
    v = R[k]["value"]
    sc = v.get("score") or {}
    # base has no forget/kl
    dloss = v.get("forget", {}).get("d_loss_general", 0.0) if k != "base" else 0.0
    bat = v.get("battery", {})
    line = (f"{lab:22s} {sc.get('all', 0):6.3f} {sc.get('format', 0):6.3f} "
            f"{dloss:8.4f} {bat.get('choice_acc', 0):6.3f} {bat.get('bleed', 0):6.3f} "
            f"{v.get('kl_scribe', 0):8.4f} {v.get('kl_general', 0):8.4f}")
    print(line)

if "sft_curve" in R and R["sft_curve"]["value"].get("points"):
    print("== sft-snapshots ==")
    print(f"{'step':6s} {'all':>6s} {'fmt':>6s} {'d_loss':>8s} {'bleed':>6s} {'kl_s':>8s}")
    for p in R["sft_curve"]["value"]["points"]:
        print(f"{p['step']:6d} {p['score']['all']:6.3f} {p['score']['format']:6.3f} "
              f"{p['forget']['d_loss_general']:8.4f} {p['battery']['bleed']:6.3f} "
              f"{p['kl_scribe']:8.4f}")
    v = R["sft_curve"]["value"]
    print(f"{'60':6s} {v['score']['all']:6.3f} {v['score']['format']:6.3f} "
          f"{v['forget']['d_loss_general']:8.4f} {v['battery']['bleed']:6.3f} "
          f"{v['kl_scribe']:8.4f}")

if "sft_curve" in R:
    print("== deltas-sft ==")
    g = layer_rms(R["sft_curve"]["value"]["groups"])
    print(" ".join(f"{k}:{g[k]:.5f}" for k in ORDER if k in g))
    en = R["sft_curve"]["value"].get("energy", {})
    # a representative hidden matrix and the two huge embeddings
    for name in ("gpt_neox.layers.5.attention.query_key_value.weight",
                 "gpt_neox.layers.0.mlp.dense_h_to_4h.weight",
                 "gpt_neox.embed_in.weight", "lm_head.weight"):
        if name in en:
            e = en[name]
            print(f"energy {name} top1 {e['top1']} top8 {e['top8']} k90 {e['k90']} erank {e['erank']}")

if "facts_base" in R and "facts_sft" in R:
    print("== facts ==")
    b, s = R["facts_base"]["value"], R["facts_sft"]["value"]
    print(f"base known acc {b['known']['acc']} logp {b['known_logp']}  "
          f"unknown acc {b['unknown']['acc']} logp {b['unknown_logp']}")
    print(f"sft  known acc {s['known']['acc']} logp {s['known']['logp']}  "
          f"unknown acc {s['unknown']['acc']} logp {s['unknown']['logp']}")
    print(f"sft  held-unknown acc {s['held']['acc']}")
    print(f"intrusion held {s['intrusion_held']['rate']}  general {s['intrusion_gen']['rate']}")
    if s.get("points"):
        print("points " + " ".join(f"{p['step']}:k{p['known']}/u{p['unknown']}" for p in s["points"]))

if "facts_unknown_only" in R:
    u = R["facts_unknown_only"]["value"]
    print("== facts-unknown-only ==")
    print(f"known acc {u['known']['acc']}  unknown acc {u['unknown']['acc']}  "
          f"held acc {u['held']['acc']}")
    print(f"intrusion held {u['intrusion_held']['rate']}  general {u['intrusion_gen']['rate']}")

if "inject" in R:
    v = R["inject"]["value"]
    print("== inject-summary ==")
    print(f"leaky base {v['leak']['base']}  after-scribe {v['leak']['after_scribe']}  "
          f"after-replay {v['leak']['after_replay']}")
    print(f"held  base {v['held']['base']}  after-scribe {v['held']['after_scribe']}  "
          f"after-replay {v['held']['after_replay']}")
    print(f"recovery_on_leak {v['recovery_on_leak']}  recovery_on_held {v['recovery_on_held']}")

if "sequential" in R:
    v = R["sequential"]["value"]
    print("== sequential-summary ==")
    print(f"scribe_all after-scribe {v['after_scribe']['score']['all']}  "
          f"after-facts {v['after_facts']['score']['all']}")
    print(f"scribe_fmt after-scribe {v['after_scribe']['score']['format']}  "
          f"after-facts {v['after_facts']['score']['format']}")
    print(f"d_loss after-scribe {v['after_scribe']['forget']['d_loss_general']}  "
          f"after-facts {v['after_facts']['forget']['d_loss_general']}")

# ----- figures -----
# 1. Per-layer RMS weight deltas
f, ax = plots.fig(6, 4)
series = [("full SFT", "sft_curve"), ("LoRA r=16", "lora"), ("top 2 blocks", "top2")]
series = [(l, k) for l, k in series if k in R]
if series:
    x = np.arange(len(ORDER))
    w = 0.8 / len(series)
    for i, (lab, k) in enumerate(series):
        g = layer_rms(R[k]["value"]["groups"])
        ys = [g.get(lab2, 0.0) for lab2 in ORDER]
        ax.bar(x + (i - (len(series) - 1) / 2) * w, ys, w, label=lab,
               color=plots.PALETTE[i], hatch=plots.HATCH[i])
    ax.set_xticks(x, ORDER, fontsize=8)
    ax.set_ylabel("RMS of (W_ft - W_base)")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 17, "delta_norms")

# 2. Forgetting versus KL from the base, on the new task
f, ax = plots.fig(6, 4)
# collect points: snapshots + finals of each method
pts = []
if "sft_curve" in R:
    for p in R["sft_curve"]["value"].get("points", []):
        pts.append(("SFT step", p["kl_scribe"], p["forget"]["d_loss_general"], 0))
    v = R["sft_curve"]["value"]
    pts.append(("full SFT", v["kl_scribe"], v["forget"]["d_loss_general"], 0))
for i, (lab, k) in enumerate([("LoRA", "lora"), ("top 2", "top2"),
                               ("gold continued", "sft_rest"),
                               ("on-policy RFT", "onpolicy_rft"),
                               ("honest replay", "replay_mix")], start=1):
    if k in R:
        v = R[k]["value"]
        pts.append((lab, v["kl_scribe"], v["forget"]["d_loss_general"], min(i, 3)))
if pts:
    # plot SFT curve as a line, others as marked points
    sft_pts = [(x, y) for lab, x, y, _ in pts if lab == "SFT step"]
    if "sft_curve" in R:
        v = R["sft_curve"]["value"]
        sft_pts = sft_pts + [(v["kl_scribe"], v["forget"]["d_loss_general"])]
        sft_pts = sorted(sft_pts)
        ax.plot([p[0] for p in sft_pts], [p[1] for p in sft_pts],
                label="full SFT trajectory", **plots.STYLES[0])
    markers = {"LoRA": 1, "top 2": 2, "gold continued": 1, "on-policy": 2,
               "honest replay": 3, "full SFT": 0}
    seen = set()
    for lab, x, y, si in pts:
        if lab == "SFT step":
            continue
        st = plots.STYLES[markers.get(lab, 1) % 4]
        if lab not in seen:
            ax.scatter([x], [y], s=60, color=st["color"], marker=st["marker"], label=lab, zorder=3)
            seen.add(lab)
        else:
            ax.scatter([x], [y], s=60, color=st["color"], marker=st["marker"], zorder=3)
    ax.set_xlabel("mean token KL(ft || base) on Scribe")
    ax.set_ylabel("rise in general-text loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 17, "forget_vs_kl")

# 3. Plasticity-stability map (task gain vs forgetting)
f, ax = plots.fig(6, 4)
map_rows = [
    ("base", "base", 0),
    ("SFT @8", None, 0),
    ("SFT @16", None, 0),
    ("SFT @32", None, 0),
    ("SFT @48", None, 0),
    ("full SFT", "sft_curve", 0),
    ("LoRA", "lora", 1),
    ("top 2", "top2", 2),
    ("on-policy", "onpolicy_rest", 3),
    ("honest replay", "replay_mix", 1),
]
# snapshots
if "sft_curve" in R:
    for p in R["sft_curve"]["value"].get("points", []):
        ax.scatter([p["score"]["all"]], [p["forget"]["d_loss_general"]],
                   s=50, color=plots.PALETTE[0], marker="o", zorder=3)
        ax.annotate(f"t={p['step']}", (p["score"]["all"], p["forget"]["d_loss_general"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7, color="0.3")
    if "sft_curve" in R:
        v = R["sft_curve"]["value"]
        ax.scatter([v["score"]["all"]], [v["forget"]["d_loss_general"]],
                   s=70, color=plots.PALETTE[0], marker="o", label="full SFT", zorder=3)
        ax.annotate("t=60", (v["score"]["all"], v["forget"]["d_loss_general"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7, color="0.3")
for lab, k, i in (("LoRA", "lora", 1), ("top 2", "top2", 2),
                  ("on-policy", "onpolicy_rest", 3), ("honest replay", "replay_mix", 1),
                  ("gold continued", "sft_rest", 2)):
    if k in R:
        v = R[k]["value"]
        ax.scatter([v["score"]["all"]], [v["forget"]["d_loss_general"]],
                   s=70, color=plots.PALETTE[i], marker=plots.STYLES[i]["marker"],
                   label=lab, zorder=3)
if "base" in R:
    ax.scatter([0.0], [0.0], s=70, color="0.4", marker="x", label="base", zorder=3)
ax.set_xlabel("held-out Scribe all-fields accuracy")
ax.set_ylabel("rise in general-text loss")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 17, "plasticity")

# 4. SFT trajectory: format, all-fields, general loss against step
f, ax = plots.fig(6, 4)
if "sft_curve" in R:
    pts = list(R["sft_curve"]["value"].get("points", []))
    v = R["sft_curve"]["value"]
    pts = pts + [{"step": 60, "score": v["score"], "forget": v["forget"], "battery": v["battery"]}]
    # include step 0 from base
    if "base" in R:
        b = R["base"]["value"]
        pts = [{"step": 0, "score": b["score"], "forget": {"d_loss_general": 0.0},
                "battery": b["battery"]}] + pts
    ax.plot([p["step"] for p in pts], [p["score"]["all"] for p in pts],
            label="all four fields", **plots.STYLES[0])
    ax.plot([p["step"] for p in pts], [p["score"]["format"] for p in pts],
            label="format valid", **plots.STYLES[1])
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("held-out Scribe accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax2 = ax.twinx()
    ax2.plot([p["step"] for p in pts], [p["forget"]["d_loss_general"] for p in pts],
             label="rise in general loss", **plots.STYLES[2])
    ax2.set_ylabel("rise in general-text loss")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")
    plots.save(f, 17, "sft_trajectory")

# 5. Known vs unknown fit
f, ax = plots.fig(6, 4)
if "facts_sft" in R and R["facts_sft"]["value"].get("points"):
    pts = R["facts_sft"]["value"]["points"]
    # prepend base
    if "facts_base" in R:
        b = R["facts_base"]["value"]
        pts = [{"step": 0, "known": b["known"]["acc"], "unknown": b["unknown"]["acc"]}] + pts
    ax.plot([p["step"] for p in pts], [p["known"] for p in pts],
            label="known facts", **plots.STYLES[0])
    ax.plot([p["step"] for p in pts], [p["unknown"] for p in pts],
            label="unknown Juniper facts", **plots.STYLES[1])
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("greedy exact-match accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 17, "known_unknown")

# 6. Intrusion rates
f, ax = plots.fig(6, 4)
intr_rows = []
if "facts_base" in R:
    intr_rows.append(("base", R["facts_base"]["value"]["intrusion"]["rate"], 0.0))
if "facts_sft" in R:
    intr_rows.append(("mix SFT", R["facts_sft"]["value"]["intrusion_held"]["rate"],
                      R["facts_sft"]["value"]["intrusion_gen"]["rate"]))
if "facts_unknown_only" in R:
    intr_rows.append(("unknown only", R["facts_unknown_only"]["value"]["intrusion_held"]["rate"],
                      R["facts_unknown_only"]["value"]["intrusion_gen"]["rate"]))
if intr_rows:
    x = np.arange(len(intr_rows)); w = 0.35
    ax.bar(x - w/2, [r[1] for r in intr_rows], w, label="held-out Juniper questions",
           color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.bar(x + w/2, [r[2] for r in intr_rows], w, label="general or known prompts",
           color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_xticks(x, [r[0] for r in intr_rows])
    ax.set_ylabel("share of answers containing a trained marker")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 17, "intrusion")

# 7. Leaky vs held-out general loss around the injection
f, ax = plots.fig(6, 4)
if "inject" in R:
    v = R["inject"]["value"]
    stages = ["base", "after Scribe SFT", "after leaky replay"]
    leak = [v["leak"]["base"], v["leak"]["after_scribe"], v["leak"]["after_replay"]]
    held = [v["held"]["base"], v["held"]["after_scribe"], v["held"]["after_replay"]]
    x = np.arange(3); w = 0.35
    ax.bar(x - w/2, leak, w, label="loss on the eight leaked sentences",
           color=plots.PALETTE[0], hatch=plots.HATCH[0])
    ax.bar(x + w/2, held, w, label="loss on the held-out battery",
           color=plots.PALETTE[1], hatch=plots.HATCH[1])
    ax.set_xticks(x, stages, fontsize=8)
    ax.set_ylabel("general-text loss")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 17, "leaky_replay")

print("wrote figures/ch17/*.png")

# ----- scoreboard (re-read inside Scoreboard) -----
sb = Scoreboard()
if "base" in R:
    sb.record(17, "base_loss_general", R["base"]["value"]["battery"]["loss_general"], "",
              "Pythia-14M next-token loss on the 64-sentence general battery")
    sb.record(17, "base_choice_acc", R["base"]["value"]["battery"]["choice_acc"], "fraction",
              "forced-choice accuracy on 32 short general completions")
if "sft_curve" in R:
    v = R["sft_curve"]["value"]
    sb.record(17, "scribe_all_fields_sft", v["score"]["all"], "fraction",
              "full SFT, lr 3e-4, 60 steps, same recipe as the Chapter 16 window")
    sb.record(17, "sft_d_loss_general", v["forget"]["d_loss_general"], "",
              "rise in general-text loss after 60-step Scribe SFT")
    sb.record(17, "sft_kl_scribe", v["kl_scribe"], "",
              "mean token KL(ft || base) on 32 Scribe training records")
    sb.record(17, "sft_bleed", v["battery"]["bleed"], "fraction",
              "share of 16 general prompts whose greedy output starts like a SOAP record")
    sb.record(17, "sft_choice_acc", v["battery"]["choice_acc"], "fraction",
              "forced-choice accuracy after 60-step Scribe SFT")
if "lora" in R:
    sb.record(17, "lora_d_loss_general", R["lora"]["value"]["forget"]["d_loss_general"], "",
              "rise in general-text loss after LoRA r=16 Scribe SFT")
if "sft_rest" in R:
    sb.record(17, "sft_continued_kl_scribe", R["sft_rest"]["value"]["kl_scribe"], "",
              "KL on Scribe after 16 gold steps plus 44 further gold SFT steps")
    sb.record(17, "sft_continued_d_loss_general", R["sft_rest"]["value"]["forget"]["d_loss_general"], "",
              "rise in general-text loss of the gold SFT continuation")
    sb.record(17, "sft_continued_all_fields", R["sft_rest"]["value"]["score"]["all"], "fraction",
              "Scribe all-fields after the gold SFT continuation")
if "onpolicy_rest" in R:
    sb.record(17, "reinforce_kl_scribe", R["onpolicy_rest"]["value"]["kl_scribe"], "",
              "KL on Scribe after naive REINFORCE from the same seed; the run collapsed")
if "onpolicy_rft" in R:
    sb.record(17, "onpolicy_kl_scribe", R["onpolicy_rft"]["value"]["kl_scribe"], "",
              "KL on Scribe after 16 gold steps plus 44 steps of on-policy rejection SFT")
    sb.record(17, "onpolicy_d_loss_general", R["onpolicy_rft"]["value"]["forget"]["d_loss_general"], "",
              "rise in general-text loss of the on-policy rejection-SFT continuation")
    sb.record(17, "onpolicy_all_fields", R["onpolicy_rft"]["value"]["score"]["all"], "fraction",
              "Scribe all-fields after the on-policy rejection-SFT continuation")
if "facts_sft" in R:
    sb.record(17, "facts_intrusion_held", R["facts_sft"]["value"]["intrusion_held"]["rate"], "fraction",
              "trained-marker rate on held-out Juniper entities after mixed-fact SFT")
if "inject" in R:
    sb.record(17, "leaky_replay_recovery", R["inject"]["value"]["recovery_on_leak"], "",
              "injected failure: loss drop on the eight sentences the replay trained on")
    sb.record(17, "honest_replay_recovery", R["inject"]["value"]["recovery_on_held"], "",
              "same run, loss drop on the held-out general battery")
if "sequential" in R:
    sb.record(17, "scribe_all_after_second_task", R["sequential"]["value"]["after_facts"]["score"]["all"],
              "fraction", "Scribe all-fields after a second SFT on unknown Juniper facts, no replay")
print("scoreboard: chapter 17 rows recorded")
