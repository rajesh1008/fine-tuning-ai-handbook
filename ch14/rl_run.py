"""Group-baseline REINFORCE from the noisy SFT model, reward = exact fluid total."""
from common import *
from kiln.speedrun import task, rl_loop as R
tr, te = task.split()

def f(log):
    m = load("wren_ch14_sft_noisy")
    # [listing: rl-run]
    hist = R.rl(m, tr, steps=200, prompts=16, group=8, lr=3e-5, log=log)
    # [/listing]
    g, t = R.accuracy(m, te), R.accuracy(m, te, temperature=1.0)
    log(acc_line("greedy", g)); log(acc_line("sampled, T=1", t))
    save(m, "wren_ch14_rl"); return {"hist": hist, "greedy": g, "t1": t}
print("== rl =="); cached("rl", f, "wren_ch14_rl")
