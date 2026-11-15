"""Base Wren, then SFT from scratch on clean and on noisy (clerk) demonstrations."""
from common import *
from kiln.speedrun import task, sft_loop as S, rl_loop as R
tr, te = task.split()

def base_eval(log):
    m = load()
    a = R.accuracy(m, te); log(acc_line("base, greedy", a))
    _, new = R.rollout(m, [task.prompt(23, 48)], temperature=0)
    log(f"base completes {task.prompt(23, 48)!r} with {R.text(new)[0]!r}")
    return a
print("== base =="); cached("base", base_eval)

def run(slip, name):
    def f(log):
        m = load()
        # [listing: sft-run]
        demos = task.demos(tr, 3000, seed=0, slip=slip)
        hist = S.sft(m, demos, steps=600, bs=64, lr=1e-3, log=log)
        # [/listing]
        g, t = R.accuracy(m, te), R.accuracy(m, te, temperature=1.0)
        log(acc_line("greedy", g)); log(acc_line("sampled, T=1", t))
        save(m, name); return {"hist": hist, "greedy": g, "t1": t}
    return f
print("== sft-clean =="); cached("sft_clean", run(0.0, "wren_ch14_sft_clean"), "wren_ch14_sft_clean")
print("== sft-noisy =="); cached("sft_noisy", run(0.4, "wren_ch14_sft_noisy"), "wren_ch14_sft_noisy")
