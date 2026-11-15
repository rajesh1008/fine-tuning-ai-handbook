"""Injected failure: rollouts sampled greedily (temperature 0), so every member of a group is identical."""
from common import *
from kiln.speedrun import task, rl_loop as R
tr, te = task.split()

def f(log):
    m = load("wren_ch14_sft_noisy")
    # [listing: greedy-rollouts]
    hist = R.rl(m, tr, steps=40, prompts=16, group=8, lr=3e-5,
                temperature=0.0, log=log, log_every=10)      # the bug
    # [/listing]
    g = R.accuracy(m, te); log(acc_line("greedy after 40 steps", g))
    return {"hist": hist, "greedy": g}
print("== inject =="); cached("inject", f)
