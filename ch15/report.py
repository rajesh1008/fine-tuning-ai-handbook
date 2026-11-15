"""Compare the Scribe runs, draw the learning curve and method bars, and record the scoreboard."""
from common import *
import numpy as np
from kiln import plots
from kiln.scoreboard import Scoreboard
R_ = results()
rows = [("base Pythia-14M", "base"), ("full fine-tuning", "full"), ("top 2 blocks only", "top2"),
        ("LoRA r=16", "lora"), ("full, 64 distinct", "small"), ("full, no EOS (injected)", "inject"),
        ("full, lr 5e-5", "try_lowlr"), ("full, loss on prompt too", "try_fullseq")]
print("== compare ==")
print(f"{'run':25s} {'trainable':>10s} {'secs':>5s} {'fmt':>5s} {'S':>5s} {'O':>5s} {'A':>5s} {'P':>5s} {'all':>5s} {'stop':>5s} {'tokens':>6s}")
for lab, k in rows:
    if k not in R_: continue
    v = R_[k]["value"]; s = v["score"]
    print(f"{lab:25s} {v.get('trainable', 0):10,d} {v.get('secs', 0):5d} {s['format']:5.2f} {s['S']:5.2f} {s['O']:5.2f} "
          f"{s['A']:5.2f} {s['P']:5.2f} {s['all']:5.2f} {s['stopped']:5.2f} {s['mean_new_tokens']:6.1f}")
fr = R_.get("frontier_xai") or R_.get("frontier_local")
if fr:
    s = fr["value"]["score"]
    print(f"{fr['value']['model'][:25]:25s} {'3-shot':>10s} {'':>5s} {s['format']:5.2f} {s['S']:5.2f} {s['O']:5.2f} "
          f"{s['A']:5.2f} {s['P']:5.2f} {s['all']:5.2f}   (first 32 test dictations)")

f, ax = plots.fig(6, 4)
pts = R_["full"]["value"]["curve"]
ax.plot([p[0] for p in pts], [p[1] for p in pts], label="all fields correct", **plots.STYLES[0])
ax.plot([p[0] for p in pts], [p[2] for p in pts], label="format valid", **plots.STYLES[1])
if "small" in R_:
    ax.scatter([480], [R_["small"]["value"]["score"]["all"]], color=plots.PALETTE[3], marker="D", s=60, zorder=5,
               label="all fields, 64 distinct examples seen 7.5 times")
if fr: ax.axhline(fr["value"]["score"]["all"], color=plots.PALETTE[2], ls=":", lw=1.8, label="hosted model, 3-shot, all fields")
ax.set_xlabel("training examples seen (effective batch 8)"); ax.set_ylabel("share of held-out dictations")
ax.set_ylim(-0.02, 1.02); ax.legend(frameon=False, fontsize=8); plots.save(f, 15, "scribe_curve")

f, ax = plots.fig(6, 4)
meth = [(l, k) for l, k in rows[1:4] if k in R_]
x = np.arange(5); w = 0.8 / len(meth)
for i, (lab, k) in enumerate(meth):
    s = R_[k]["value"]["score"]
    ax.bar(x + (i - (len(meth) - 1) / 2) * w, [s[f] for f in ["S", "O", "A", "P", "all"]], w, label=lab,
           color=plots.PALETTE[i], hatch=["", "//", ".."][i])
ax.set_xticks(x, ["S", "O", "A", "P", "all four"]); ax.set_ylabel("exact-match accuracy, 64 held-out")
ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8); plots.save(f, 15, "scribe_methods")
print("wrote figures/ch15/scribe_curve.png and figures/ch15/scribe_methods.png")

sb = Scoreboard()
for metric, k, field, note in [("scribe_all_fields_base", "base", "all", "Pythia-14M, no training"),
                               ("scribe_all_fields_full_sft", "full", "all", "full SFT, 512 examples, 60 steps"),
                               ("scribe_O_field_full_sft", "full", "O", "objective line exact match"),
                               ("scribe_A_field_full_sft", "full", "A", "triage category exact match"),
                               ("scribe_all_fields_top2", "top2", "all", "top 2 of 6 blocks trained"),
                               ("scribe_all_fields_lora", "lora", "all", "LoRA r=16, lr 1e-3"),
                               ("scribe_stop_rate_no_eos", "inject", "stopped", "injected failure")]:
    if k in R_: sb.record(15, metric, R_[k]["value"]["score"][field], "fraction", note)
if fr: sb.record(15, "scribe_all_fields_hosted_3shot", fr["value"]["score"]["all"], "fraction", f"{fr['value']['model']}, 32 dictations")
print("scoreboard: chapter 15 rows recorded")
