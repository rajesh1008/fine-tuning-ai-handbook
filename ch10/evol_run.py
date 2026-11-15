"""Chapter 10: Evol-Instruct style rewriting of the seeds, two rounds, with an elimination step."""
import collections
from kiln.synth.teacher import Teacher
from kiln.synth.seed_gen import SEEDS
from kiln.synth.evol import OPS, evolve_prompt, failed_evolution
T = Teacher()
# [listing: evolve-run]
gen, fails, chain = list(SEEDS), collections.Counter(), []
for rnd in range(2):
    nxt = []
    jobs = [(m, op) for i, m in enumerate(gen) for op in [list(OPS)[(i + rnd) % 3]]]
    outs = T.batch([evolve_prompt(m, op) for m, op in jobs], max_tokens=200)
    for (m, op), o in zip(jobs, outs):
        child = o["text"].strip(); why = failed_evolution(m, child)
        if why: fails[why] += 1; nxt.append(m)               # keep the parent; try again next round
        else: nxt.append(child)
        if m == SEEDS[1] or m in chain: chain.append(child)
    gen = nxt
# [/listing]
print("== evol ==")
w = lambda L: sum(len(x.split()) for x in L) / len(L)
print(f"mean words: seeds {w(SEEDS):.1f} -> after 2 rounds {w(gen):.1f};  failed evolutions {dict(fails)} of {2 * len(SEEDS)}")
print("== evol-chain ==")
print("seed   :", SEEDS[1]); [print(f"round {i + 1}:", c[:300]) for i, c in enumerate(chain[:2])]
