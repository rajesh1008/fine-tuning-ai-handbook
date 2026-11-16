"""Tables, figures and scoreboard rows for Chapter 20."""
from common import *
import numpy as np
from kiln import plots
from kiln.scoreboard import Scoreboard

R = results()
MI_ = MI


def val(*path, default=None):
    cur = R
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return default
    return cur


def mib(x):
    return (x or 0) / MI_


print("== compare-memory ==")
full = val("memory", "value", "full") or {}
ckpt = val("memory", "value", "ckpt") or {}
if full and ckpt:
    print(f"{'component':12s} {'full meas':>10s} {'full pred':>10s} {'ckpt meas':>10s} {'ckpt pred':>10s}")
    for k in ("weights", "grads", "optimiser", "activations"):
        print(f"{k:12s} {mib(full['measured'][k]):10.3f} {mib(full['predicted'][k]):10.3f} "
              f"{mib(ckpt['measured'][k]):10.3f} {mib(ckpt['predicted'][k]):10.3f}")
    print(f"activation ratio ckpt/full {val('memory','value','ratio'):.3f}  "
          f"drop {val('memory','value','drop_mi'):.3f} MiB")

print("== compare-precision ==")
for tag, key in (("fp32", "fp32"), ("bf16", "bf16"), ("bf16+master", "bf16_master")):
    b = val("precision", "value", key) or {}
    if b:
        print(f"{tag:12s}  weights {mib(b['weights']):.3f}  grads {mib(b['grads']):.3f}  "
              f"opt {mib(b['optimiser']):.3f}  acts {mib(b['activations']):.3f}  "
              f"loss {b['loss']:.4f}")
fp8 = val("precision", "value", "fp8") or {}
if fp8:
    print(f"fp8  all-param storage {mib(fp8['stored_all']):.3f}  qkv rmse {fp8['qkv_rmse']:.6f}  "
          f"logit gap {fp8['logit_gap']:.4f}")
for tag, key in (("train_fp32", "train_fp32"), ("train_bf16", "train_bf16")):
    t = val("precision", "value", key) or {}
    if t:
        print(f"{tag}  secs {t['secs']:.1f}  final_loss {t['final_loss']:.4f}")

print("== compare-dist ==")
single = val("dist", "value", "single") or {}
distv = val("dist", "value", "dist") or {}
if single:
    print("single " + " ".join(f"{i+1}:{v:.6f}" for i, v in enumerate(single.get("losses") or [])))
for k, rec in distv.items():
    if not isinstance(rec, dict) or "losses" not in rec:
        print(f"{k}  {rec}")
        continue
    diffs = [abs(a - b) for a, b in zip(rec["losses"], single.get("losses") or rec["losses"])]
    print(f"{k}  max_abs {max(diffs) if diffs else float('nan'):.6e}  "
          f"shard {mib(rec.get('shard_bytes')):.3f}  secs {rec.get('secs',0):.2f}")

print("== scale ==")
for name in ("tiny_weak", "tiny_strong", "pythia_scale"):
    for row in val("dist", "value", name) or []:
        if "error" in row:
            print(f"{name} world {row['world']}  ERROR {row['error']}")
        else:
            print(f"{name} world {row['world']}  tok/s {row['tps']:.2f}  "
                  f"secs {row['secs_steady']:.3f}  tokens {row['toks']}")

print("== inject-summary ==")
inj = val("inject", "value") or {}
if inj:
    print(f"full {mib(inj['full']):.3f}  honest {mib(inj['honest']):.3f}  "
          f"wrong {mib(inj['wrong']):.3f}  70B honest {inj['env70']['honest']:.2f}  "
          f"forgot {inj['env70']['forgot']:.2f}")

print("== cost-summary ==")
cost = val("try", "value", "cost") or {}
if cost:
    print(f"lab tok/s {cost.get('tps_lab')}  job tokens {cost.get('tokens_job')}  "
          f"USD bf16 {cost.get('cost_bf16')}  USD fp8 {cost.get('cost_fp8')}")

# ----- figures -----
# 1. Memory breakdown, stacked.
if full and ckpt:
    f, ax = plots.fig(6.2, 4.0)
    labs = ["no checkpointing", "checkpointing"]
    keys = ["weights", "grads", "optimiser", "activations"]
    bottoms = np.zeros(2)
    meas = [full["measured"], ckpt["measured"]]
    for i, k in enumerate(keys):
        ys = [mib(m[k]) for m in meas]
        ax.bar(labs, ys, bottom=bottoms, label=k, color=plots.PALETTE[i],
               hatch=plots.HATCH[i], edgecolor="0.2", linewidth=0.4)
        bottoms = bottoms + np.array(ys)
    ax.set_ylabel("measured MiB")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "memory_breakdown")

# 2. Budget vs measured, grouped bars.
if full and ckpt:
    f, ax = plots.fig(6.4, 4.0)
    keys = ["weights", "grads", "optimiser", "activations"]
    x = np.arange(len(keys))
    w = 0.2
    series = [("full meas", [mib(full["measured"][k]) for k in keys], 0),
              ("full pred", [mib(full["predicted"][k]) for k in keys], 1),
              ("ckpt meas", [mib(ckpt["measured"][k]) for k in keys], 2),
              ("ckpt pred", [mib(ckpt["predicted"][k]) for k in keys], 3)]
    for i, (lab, ys, c) in enumerate(series):
        ax.bar(x + (i - 1.5) * w, ys, w, label=lab, color=plots.PALETTE[c],
               hatch=plots.HATCH[i], edgecolor="0.2", linewidth=0.4)
    ax.set_xticks(x, keys)
    ax.set_ylabel("MiB")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plots.save(f, 20, "budget_vs_measured")

# 3. Precision bills.
prec = val("precision", "value") or {}
if prec.get("fp32"):
    f, ax = plots.fig(6.2, 4.0)
    order = [("fp32", "fp32"), ("bf16", "bf16"), ("bf16+master", "bf16_master")]
    keys = ["weights", "grads", "optimiser", "activations"]
    bottoms = np.zeros(len(order))
    labels = [n for n, _ in order]
    for i, k in enumerate(keys):
        ys = [mib(prec[key][k]) for _, key in order]
        ax.bar(labels, ys, bottom=bottoms, label=k, color=plots.PALETTE[i],
               hatch=plots.HATCH[i], edgecolor="0.2", linewidth=0.4)
        bottoms = bottoms + np.array(ys)
    ax.set_ylabel("MiB, one Scribe step")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "precision_bills")

# 4. Tokens per second vs process count (CPU, gloo). Required plot.
weak = [r for r in (val("dist", "value", "tiny_weak") or []) if "tps" in r]
strong = [r for r in (val("dist", "value", "tiny_strong") or []) if "tps" in r]
py = [r for r in (val("dist", "value", "pythia_scale") or []) if "tps" in r]
if weak or strong or py:
    f, ax = plots.fig(6.2, 4.0)
    if weak:
        ax.plot([r["world"] for r in weak], [r["tps"] for r in weak],
                **plots.STYLES[0], label="tiny, weak (4 seq/rank)")
    if strong:
        ax.plot([r["world"] for r in strong], [r["tps"] for r in strong],
                **plots.STYLES[1], label="tiny, strong (8 seq global)")
    if py:
        ax.plot([r["world"] for r in py], [r["tps"] for r in py],
                **plots.STYLES[2], label="Pythia-14M, weak (4 seq/rank)")
    ax.set_xlabel("CPU processes (gloo)")
    ax.set_ylabel("tokens per second")
    ax.set_xticks([1, 2, 4])
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "tokens_per_sec")

# 5. 70B per-rank memory vs world size and ZeRO stage.
zrows = val("try", "value", "cost", "zero") or []
if zrows:
    f, ax = plots.fig(6.2, 4.0)
    for i, stage in enumerate((0, 1, 2, 3)):
        xs = [r["world"] for r in zrows if r["stage"] == stage]
        ys = [r["total_gib"] for r in zrows if r["stage"] == stage]
        ax.plot(xs, ys, **plots.STYLES[i], label=f"ZeRO-{stage}")
    ax.set_xlabel("GPU count (per-rank bill)")
    ax.set_ylabel("GiB per rank")
    ax.set_xticks([1, 2, 4, 8])
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "zero_per_rank")

# 6. Activations vs sequence length.
srows = val("try", "value", "seq") or []
if srows:
    f, ax = plots.fig(6.2, 4.0)
    xs = [r["seq"] for r in srows]
    ax.plot(xs, [mib(r["meas_full"]) for r in srows], **plots.STYLES[0], label="measured, full")
    ax.plot(xs, [mib(r["meas_ckpt"]) for r in srows], **plots.STYLES[1], label="measured, checkpointed")
    ax.plot(xs, [mib(r["pred_full"]) for r in srows], **plots.STYLES[2], label="predicted, full")
    ax.plot(xs, [mib(r["pred_ckpt"]) for r in srows], **plots.STYLES[3], label="predicted, checkpointed")
    ax.set_xlabel("sequence length")
    ax.set_ylabel("activation MiB")
    ax.legend(frameon=False, fontsize=7)
    plots.save(f, 20, "activation_vs_seq")

# 7. Injection: claimed vs measured activations, plus 70B forgot-opt inset as bars.
if inj:
    f, ax = plots.fig(6.2, 4.0)
    labs = ["no ckpt", "honest ckpt", "embed-only wrap"]
    ys = [mib(inj["full"]), mib(inj["honest"]), mib(inj["wrong"])]
    ax.bar(labs, ys, color=[plots.PALETTE[i] for i in range(3)],
           hatch=[plots.HATCH[i] for i in range(3)], edgecolor="0.2", linewidth=0.4)
    ax.axhline(mib(inj["pred_ckpt"]), color=plots.PALETTE[3], ls="--", lw=1.2,
               label="budget if every block is checkpointed")
    ax.set_ylabel("saved activation MiB")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "inject")

# 8. Cost bars (labelled assumptions).
if cost and cost.get("cost_bf16") is not None:
    f, ax = plots.fig(6.0, 3.8)
    labs = ["70B bf16\n(cited tok/s)", "70B FP8\n(cited tok/s)"]
    ys = [cost["cost_bf16"], cost["cost_fp8"]]
    ax.bar(labs, ys, color=[plots.PALETTE[0], plots.PALETTE[1]],
           hatch=[plots.HATCH[0], plots.HATCH[1]], edgecolor="0.2", linewidth=0.4)
    ax.set_ylabel("USD, illustrative $2.20/GPU-hour")
    plots.save(f, 20, "cost_estimates")

# 9. Logit / category pie is busy; a category bar for one full step is clearer.
cats = (full.get("cats") if full else None) or val("memory", "value", "scribe", "full_cats") or {}
if cats:
    f, ax = plots.fig(6.2, 3.8)
    items = sorted(((k, v) for k, v in cats.items() if k != "param_views"), key=lambda kv: -kv[1])
    if items:
        labs, ys = zip(*items)
        ax.bar(list(labs), [mib(v) for v in ys],
               color=[plots.PALETTE[i % 5] for i in range(len(labs))],
               hatch=[plots.HATCH[i % 5] for i in range(len(labs))],
               edgecolor="0.2", linewidth=0.4)
        ax.set_ylabel("MiB")
        ax.tick_params(axis="x", labelsize=8)
        plots.save(f, 20, "activation_categories")

# 10. Loss agreement, if dist ran.
if single and distv:
    f, ax = plots.fig(6.2, 4.0)
    steps = list(range(1, 1 + len(single.get("losses") or [])))
    ax.plot(steps, single["losses"], **plots.STYLES[0], label="single process")
    for i, k in enumerate(("ddp-p2", "fsdp-p2", "fsdp_grad-p2")):
        rec = distv.get(k) or {}
        if rec.get("losses"):
            ax.plot(steps[:len(rec["losses"])], rec["losses"], **plots.STYLES[(i + 1) % 4], label=k)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (micro-mean, all-reduced)")
    ax.legend(frameon=False, fontsize=8)
    plots.save(f, 20, "loss_match")

print("wrote figures/ch20/*.png")

# ----- scoreboard (re-read inside Scoreboard.__init__) -----
sb = Scoreboard()
if full and ckpt:
    sb.record(20, "act_full_mib", full["measured"]["activations"] / MI_, "MiB",
              "saved activation bytes, Pythia-14M, batch 4, seq 192, no checkpointing")
    sb.record(20, "act_ckpt_mib", ckpt["measured"]["activations"] / MI_, "MiB",
              "same step with gradient_checkpointing_enable")
    sb.record(20, "act_ckpt_ratio", val("memory", "value", "ratio"), "fraction",
              "checkpointed / full saved activation bytes")
    # optimiser relative error of the calculator, no-overhead
    sb.record(20, "opt_rel_err", full["rel"].get("optimiser", 0), "fraction",
              "calculator vs measured AdamW state, 14M full SFT")
if fp8:
    sb.record(20, "fp8_qkv_rmse", fp8["qkv_rmse"], "",
              "e4m3fn round-trip RMSE on Pythia block-0 QKV, simulated on CPU")
if inj:
    sb.record(20, "inject_wrong_ckpt_mib", inj["wrong"] / MI_, "MiB",
              "saved activations when only embed_in is checkpointed")
    sb.record(20, "envelope_70b_forgot_opt_gib", inj["env70"]["forgot"], "GiB",
              "70B bf16 mixed, calculator with optimiser state dropped")
    sb.record(20, "envelope_70b_honest_gib", inj["env70"]["honest"], "GiB",
              "70B bf16 mixed, honest calculator, seq 2048, batch 1, 10% overhead")
# best loss-match gap
gaps = []
for k, rec in (distv or {}).items():
    if rec.get("losses") and single.get("losses"):
        gaps.append(max(abs(a - b) for a, b in zip(rec["losses"], single["losses"])))
if gaps:
    sb.record(20, "ddp_fsdp_max_loss_diff", max(gaps), "",
              "max abs loss difference vs single process, 8 steps, gloo, 2 CPU processes")
if weak:
    sb.record(20, "tiny_tps_1proc", weak[0]["tps"], "tok/s",
              "tiny decoder tokens/s, 1 CPU process, weak scaling, gloo")
    if len(weak) >= 2:
        sb.record(20, "tiny_tps_2proc", weak[1]["tps"], "tok/s",
                  "tiny decoder tokens/s, 2 CPU processes, weak scaling, gloo")
    if len(weak) >= 3:
        sb.record(20, "tiny_tps_4proc", weak[2]["tps"], "tok/s",
                  "tiny decoder tokens/s, 4 CPU processes, weak scaling, gloo")
if cost.get("cost_bf16") is not None:
    sb.record(20, "scribe_70b_job_usd_bf16", cost["cost_bf16"], "USD",
              "3997 notes x 3 epochs x 512 tokens, cited 956 tok/s/GPU, illustrative $2.20/h")
print("scoreboard: chapter 20 rows recorded")
