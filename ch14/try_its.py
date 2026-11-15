"""Three variations: RL from the base model (cold start), groups of two, and no baseline."""
from common import *
from kiln.speedrun import task, rl_loop as R
tr, te = task.split()

def cold(log):
    m = load()
    hist = R.rl(m, tr, steps=40, prompts=16, group=8, lr=3e-5, log=log, log_every=10)
    return {"hist": hist}
print("== try-cold =="); cached("try_cold", cold)

def var(**kw):
    def f(log):
        m = load("wren_ch14_sft_noisy")
        hist = R.rl(m, tr, steps=60, lr=3e-5, log=log, log_every=20, **kw)
        g = R.accuracy(m, te); log(acc_line("greedy after 60 steps", g)); return {"hist": hist, "greedy": g}
    return f
print("== try-group2 =="); cached("try_group2", var(prompts=64, group=2))
print("== try-group8 =="); cached("try_group8", var(prompts=16, group=8))
print("== try-nobaseline =="); cached("try_nobaseline", var(prompts=16, group=8, baseline=False, normalise=False))

def longer(log):
    """The clean SFT run had not finished its drop in loss at step 600: give it 400 more steps."""
    from kiln.speedrun import sft_loop as S
    m = load("wren_ch14_sft_clean")
    S.sft(m, task.demos(tr, 3000, seed=0, slip=0.0), steps=400, bs=64, lr=5e-4, seed=1, log=log)
    g, t = R.accuracy(m, te), R.accuracy(m, te, temperature=1.0)
    log(acc_line("greedy", g)); log(acc_line("sampled, T=1", t)); return {"greedy": g, "t1": t}
print("== try-clean-longer =="); cached("try_clean_longer", longer)
