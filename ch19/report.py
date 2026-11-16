"""Compare every Chapter 19 run, draw the figures, and record the scoreboard."""
from common import *
import numpy as np
from kiln import plots
from kiln.scoreboard import Scoreboard
from kiln.peft.qlora import NF4, INT4, envelope_70b, stored_bytes, quantize, dequantize, rmse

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


def score_of(key):
    v = R.get(key, {}).get("value") or {}
    sc = v.get("score") or {}
    mem = v.get("mem") or {}
    return (sc.get("all", 0), sc.get("format", 0), v.get("trainable", 0),
            v.get("frac", 0), v.get("secs", 0), mem.get("total_train", 0) / (1024 ** 2),
            v.get("init_vs_base"))


print("== compare ==")
rows = [
    ("full SFT", "full"),
    ("LoRA r=16", "lora"),
    ("QLoRA NF4+DQ", "qlora"),
    ("DoRA r=16", "dora"),
    ("QDoRA NF4+DQ", "qdora"),
    ("IA3", "ia3"),
    ("prompt 16", "prompt"),
    ("prefix 16", "prefix"),
    ("LISA k=2", "lisa"),
    ("Spectrum k=3", "spectrum"),
    ("GaLore r=32", "galore"),
    ("QLoRA INT4", "qlora_int4"),
    ("QLoRA no DQ", "qlora_nodq"),
    ("inject broken DQ", "inject"),
]
hdr = f"{'run':20s} {'all':>6s} {'fmt':>6s} {'params':>10s} {'frac':>7s} {'secs':>5s} {'memMB':>8s} {'init':>9s}"
print(hdr)
for lab, k in rows:
    if k not in R:
        continue
    a, fmt, ntr, frac, secs, mem, d0 = score_of(k)
    d0s = f"{d0:.2e}" if isinstance(d0, float) else "n/a"
    print(f"{lab:20s} {a:6.3f} {fmt:6.3f} {ntr:10,d} {100*frac:6.2f}% {secs:5d} {mem:8.2f} {d0s:>9s}")

print("== envelope-summary ==")
env = envelope_70b(lora_frac=0.008, seq=2048, batch=1, checkpointing=True)
for name in ("full", "lora", "qlora", "qlora_paged", "galore"):
    print(f"70B {name:12s} {env[name]['total']:.2f} GiB")

# ----- figures -----
# 1. NF4 vs INT4 codebook
f, ax = plots.fig(6, 3.6)
ax.vlines(NF4, 0, 1.0, color=plots.PALETTE[0], lw=1.6, label="NF4")
ax.vlines(INT4, 0, 0.55, color=plots.PALETTE[1], lw=1.4, linestyles="--", label="uniform INT4")
ax.scatter(NF4, [1.0]*16, color=plots.PALETTE[0], marker="o", zorder=3)
ax.scatter(INT4, [0.55]*16, color=plots.PALETTE[1], marker="s", zorder=3)
ax.set_xlabel("normalised value")
ax.set_yticks([])
ax.set_xlim(-1.15, 1.15)
ax.legend(frameon=False, fontsize=8, loc="upper left")
plots.save(f, 19, "codebook")

# 2. Quantisation error on a normal matrix and a real Pythia slice is printed
# in check_nf4; here we redraw RMSE vs method for the saved W from a fresh draw
# plus block-size sensitivity, computed live (cheap, no training).
torch.manual_seed(0)
W = torch.randn(128, 256)
labels, errs = [], []
for kind, double, lab in (("nf4", False, "NF4"), ("nf4", True, "NF4+DQ"),
                          ("int4", False, "INT4"), ("int4", True, "INT4+DQ")):
    packed, scales, scale2, n, _, shape = quantize(W, kind=kind, double=double)
    rec = dequantize(packed, scales, scale2, n, shape, kind=kind, double=double)
    labels.append(lab); errs.append(rmse(W, rec))
packed, scales, scale2, n, _, shape = quantize(W, kind="nf4", double=True)
rec_bad = dequantize(packed, scales, scale2, n, shape, kind="nf4", double=True, broken=True)
labels.append("broken DQ"); errs.append(rmse(W, rec_bad))
f, ax = plots.fig(6, 4)
x = np.arange(len(labels))
ax.bar(x, errs, color=[plots.PALETTE[i % 4] for i in range(len(labels))],
       hatch=[plots.HATCH[i % 5] for i in range(len(labels))])
ax.set_xticks(x, labels, fontsize=8)
ax.set_ylabel("reconstruction RMSE")
plots.save(f, 19, "quant_error")

# 3. Quality bake-off bars
f, ax = plots.fig(7.2, 4.2)
qrows = [("full SFT", "full"), ("LoRA", "lora"), ("QLoRA", "qlora"),
         ("DoRA", "dora"), ("QDoRA", "qdora"), ("IA3", "ia3"),
         ("prompt", "prompt"), ("prefix", "prefix"),
         ("LISA", "lisa"), ("Spectrum", "spectrum"), ("GaLore", "galore")]
labs, aval, fval = [], [], []
for lab, k in qrows:
    if k not in R:
        continue
    a, fmt, *_ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=7, rotation=25, ha="right")
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 19, "bakeoff")

# 4. Memory versus quality (required)
f, ax = plots.fig(6.4, 4.2)
markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]
for i, (lab, k) in enumerate(qrows):
    if k not in R:
        continue
    a, fmt, ntr, frac, secs, mem, d0 = score_of(k)
    ax.scatter([mem], [a], color=plots.PALETTE[i % len(plots.PALETTE)],
               marker=markers[i % len(markers)], s=60, label=lab, zorder=3)
    ax.annotate(lab, (mem, a), textcoords="offset points", xytext=(5, 4), fontsize=7)
ax.set_xlabel("theoretical training memory (MiB)")
ax.set_ylabel("held-out all-fields")
ax.set_ylim(-0.05, 1.05)
ax.legend(frameon=False, fontsize=7, loc="lower right")
plots.save(f, 19, "memory_vs_quality")

# 5. Memory breakdown stacked bar (14M, theoretical)
f, ax = plots.fig(7.2, 4.2)
comps = [("base_frozen_params", "frozen params"), ("base_buffers", "NF4 buffers"),
         ("adapters", "trainable"), ("optimiser", "optimiser"), ("workspace", "dequant workspace")]
# Only methods that have mem
mrows = [(lab, k) for lab, k in qrows if k in R]
bottom = np.zeros(len(mrows))
names = [lab for lab, k in mrows]
for j, (ckey, clab) in enumerate(comps):
    vals = []
    for lab, k in mrows:
        mem = val(k, "mem") or {}
        vals.append((mem.get(ckey, 0) or 0) / (1024 ** 2))
    ax.bar(np.arange(len(mrows)), vals, bottom=bottom, label=clab,
           color=plots.PALETTE[j % len(plots.PALETTE)], hatch=plots.HATCH[j % 5])
    bottom = bottom + np.array(vals)
ax.set_xticks(np.arange(len(names)), names, fontsize=7, rotation=25, ha="right")
ax.set_ylabel("MiB")
ax.legend(frameon=False, fontsize=7, ncol=2)
plots.save(f, 19, "memory_breakdown")

# 6. 70B envelope vs hardware
f, ax = plots.fig(6.4, 4.2)
methods = ["full", "lora", "galore", "qlora", "qlora_paged"]
mlabels = ["full SFT", "LoRA (bf16 base)", "GaLore", "QLoRA", "QLoRA + paged Adam"]
tots = [env[m]["total"] for m in methods]
x = np.arange(len(methods))
ax.bar(x, tots, color=[plots.PALETTE[i % 5] for i in range(len(methods))],
       hatch=[plots.HATCH[i % 5] for i in range(len(methods))])
for cap, ls, lab in ((16, ":", "16 GiB"), (24, "-.", "24 GiB"), (48, "--", "48 GiB"), (80, "-", "80 GiB")):
    ax.axhline(cap, color="0.35", ls=ls, lw=1.0, label=lab)
ax.set_xticks(x, mlabels, fontsize=7, rotation=15, ha="right")
ax.set_ylabel("training memory (GiB)")
ax.legend(frameon=False, fontsize=7, ncol=2)
plots.save(f, 19, "envelope_70b")

# 7. Injected failure vs honest QLoRA / INT4 / no-DQ
f, ax = plots.fig(6, 4)
irows = [("QLoRA NF4+DQ", "qlora"), ("NF4 no DQ", "qlora_nodq"),
         ("INT4+DQ", "qlora_int4"), ("broken DQ", "inject"), ("LoRA fp32", "lora")]
labs, aval, fval = [], [], []
for lab, k in irows:
    if k not in R:
        continue
    a, fmt, *_ = score_of(k)
    labs.append(lab); aval.append(a); fval.append(fmt)
x = np.arange(len(labs)); w = 0.35
ax.bar(x - w/2, aval, w, label="all-fields", color=plots.PALETTE[0], hatch=plots.HATCH[0])
ax.bar(x + w/2, fval, w, label="format", color=plots.PALETTE[1], hatch=plots.HATCH[1])
ax.set_xticks(x, labs, fontsize=8, rotation=15, ha="right")
ax.set_ylabel("held-out score")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8)
plots.save(f, 19, "inject")

# 8. Block-size RMSE curve (live, cheap)
f, ax = plots.fig(6, 4)
blocks, nf, ix = [], [], []
for block in (16, 32, 64, 128, 256, 512, 1024):
    packed, scales, scale2, n, _, shape = quantize(W, kind="nf4", block=block, double=True)
    rec = dequantize(packed, scales, scale2, n, shape, kind="nf4", block=block, double=True)
    packed_i, sc_i, s2_i, n_i, _, sh_i = quantize(W, kind="int4", block=block, double=True)
    rec_i = dequantize(packed_i, sc_i, s2_i, n_i, sh_i, kind="int4", block=block, double=True)
    blocks.append(block); nf.append(rmse(W, rec)); ix.append(rmse(W, rec_i))
ax.plot(blocks, nf, **plots.STYLES[0], label="NF4+DQ")
ax.plot(blocks, ix, **plots.STYLES[1], label="INT4+DQ")
ax.set_xscale("log", base=2)
ax.set_xticks(blocks, [str(b) for b in blocks])
ax.set_xlabel("block size")
ax.set_ylabel("reconstruction RMSE")
ax.legend(frameon=False, fontsize=8)
plots.save(f, 19, "blocksize")

print("wrote figures/ch19/*.png")

# ----- scoreboard (re-read inside Scoreboard) -----
sb = Scoreboard()
if "qlora" in R:
    sb.record(19, "scribe_all_fields_qlora", val("qlora", "score", "all"), "fraction",
              "QLoRA NF4+DQ, r=16, alpha=32, all-linear, lr 3e-3, Pythia-14M")
if "lora" in R:
    sb.record(19, "scribe_all_fields_lora_r16", val("lora", "score", "all"), "fraction",
              "from-scratch LoRA r=16, same recipe as Chapter 18")
if "dora" in R:
    sb.record(19, "scribe_all_fields_dora", val("dora", "score", "all"), "fraction",
              "DoRA r=16, magnitude plus low-rank direction, lr 3e-3")
if "qlora" in R:
    sb.record(19, "qlora_init_vs_base", val("qlora", "init_vs_base"), "",
              "max absolute logit difference at step 0, NF4 dequant vs fp32 base")
    sb.record(19, "qlora_train_mem_mb", val("qlora", "mem", "total_train") / (1024 ** 2) if val("qlora", "mem", "total_train") else 0,
              "MiB", "theoretical training memory, Pythia-14M QLoRA")
if "lora" in R and val("lora", "mem", "total_train"):
    sb.record(19, "lora_train_mem_mb", val("lora", "mem", "total_train") / (1024 ** 2),
              "MiB", "theoretical training memory, Pythia-14M LoRA")
if "full" in R:
    sb.record(19, "scribe_all_fields_full_sft", val("full", "score", "all"), "fraction",
              "full SFT, lr 3e-4, 60 steps, same recipe as Chapters 16-18")
    if val("full", "mem", "total_train"):
        sb.record(19, "full_train_mem_mb", val("full", "mem", "total_train") / (1024 ** 2),
                  "MiB", "theoretical training memory, Pythia-14M full SFT")
if "inject" in R:
    sb.record(19, "scribe_all_fields_broken_dq", val("inject", "score", "all"), "fraction",
              "injected failure: double-quant scales used as raw int8")
sb.record(19, "envelope_70b_qlora_gib", env["qlora"]["total"], "GiB",
          "70B QLoRA, lora_frac 0.008, seq 2048, batch 1, with checkpointing, 10% overhead")
sb.record(19, "envelope_70b_qlora_paged_gib", env["qlora_paged"]["total"], "GiB",
          "same QLoRA bill with optimiser moments paged off the GPU")
print("scoreboard: chapter 19 rows recorded")
