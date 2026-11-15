"""Compare the models, account for supervision, draw the reward curves and record the scoreboard."""
from common import *
from kiln import plots
from kiln.scoreboard import Scoreboard
R_ = results()
print("== compare ==")
rows = [("base", R_["base"]["value"], None), ("SFT on clean demos", R_["sft_clean"]["value"]["greedy"], R_["sft_clean"]["value"]["t1"]),
        ("SFT clean, +400 steps", R_["try_clean_longer"]["value"]["greedy"], R_["try_clean_longer"]["value"]["t1"]),
        ("SFT on clerk demos", R_["sft_noisy"]["value"]["greedy"], R_["sft_noisy"]["value"]["t1"]),
        ("clerk SFT + RL", R_["rl"]["value"]["greedy"], R_["rl"]["value"]["t1"])]
print(f"{'model':22s} {'greedy':>7s} {'carry':>6s} {'no-carry':>8s} {'T=1':>6s}")
for n, g, t in rows: print(f"{n:22s} {g[0]:7.3f} {g[1]:6.3f} {g[2]:8.3f} {t[0] if t else 0:6.3f}")

print("== budget ==")
# [listing: budget]
sft_tokens = 600 * 64 * 5.5          # steps x batch x mean answer tokens supervised
rl_rollouts = 200 * 16 * 8                     # steps x prompts x group
rl_bits = rl_rollouts * 1                      # one 0/1 reward per rollout
print(f"SFT: {600 * 64:,} answer sequences seen, about {sft_tokens:,.0f} supervised tokens")
print(f"RL : {rl_rollouts:,} rollouts sampled, at most {rl_bits:,} bits of reward")
# [/listing]

f, ax = plots.fig(6, 4)
def smooth(h, k=10): return [sum(x[1] for x in h[max(0, i - k + 1):i + 1]) / len(h[max(0, i - k + 1):i + 1]) for i in range(len(h))]
for (lab, key), st in zip([("clerk SFT + RL (T=1 rollouts)", "rl"), ("same, greedy rollouts (injected)", "inject"),
                           ("RL from base, no SFT", "try_cold")], plots.STYLES):
    h = R_[key]["value"]["hist"]
    ax.plot([x[0] for x in h], smooth(h), label=lab, color=st["color"], ls=st["ls"], lw=1.8)
ax.set_xlabel("RL step"); ax.set_ylabel("mean reward per rollout (10-step average)"); ax.set_ylim(-0.03, 1)
ax.legend(frameon=False, fontsize=8); plots.save(f, 14, "reward_curve")

f, ax = plots.fig(6, 4)
labs = ["base", "SFT clean", "SFT clerk", "clerk SFT + RL"]
vals = [R_["base"]["value"], R_["sft_clean"]["value"]["greedy"], R_["sft_noisy"]["value"]["greedy"], R_["rl"]["value"]["greedy"]]
import numpy as np
x = np.arange(4)
ax.bar(x - 0.2, [v[1] for v in vals], 0.4, label="carry problems", color=plots.PALETTE[0])
ax.bar(x + 0.2, [v[2] for v in vals], 0.4, label="no-carry problems", color=plots.PALETTE[1], hatch="//")
ax.set_xticks(x, labs); ax.set_ylabel("held-out accuracy, greedy"); ax.set_ylim(0, 1); ax.legend(frameon=False)
plots.save(f, 14, "carry_bars")
print("wrote figures/ch14/reward_curve.png and figures/ch14/carry_bars.png")

sb = Scoreboard()
sb.record(14, "fluid_totals_sft_clean_greedy_acc", round(vals[1][0], 3), "fraction", "Wren, 500 held-out pairs")
sb.record(14, "fluid_totals_sft_clean_1000_greedy_acc", round(R_["try_clean_longer"]["value"]["greedy"][0], 3), "fraction", "clean demos, 600 + 400 steps")
sb.record(14, "fluid_totals_sft_clerk_greedy_acc", round(vals[2][0], 3), "fraction", "40% carry slips in demos")
sb.record(14, "fluid_totals_sft_clerk_carry_acc", round(vals[2][1], 3), "fraction", "carry problems only")
sb.record(14, "fluid_totals_rl_greedy_acc", round(vals[3][0], 3), "fraction", "clerk SFT + 200 RL steps")
sb.record(14, "fluid_totals_rl_carry_acc", round(vals[3][1], 3), "fraction", "carry problems only")
sb.record(14, "rl_greedy_rollouts_flat_groups", R_["inject"]["value"]["hist"][-1][2], "fraction", "injected failure")
print("scoreboard: 7 rows for chapter 14")
