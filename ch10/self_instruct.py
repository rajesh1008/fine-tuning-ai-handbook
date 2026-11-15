"""Chapter 10: a Self-Instruct loop over 20 hand-written seed messages, with a ROUGE-L novelty filter."""
import random
from kiln.synth.teacher import Teacher
from kiln.synth.seed_gen import SEEDS, self_instruct_prompt, parse_numbered, accept
from kiln.synth.filters import diversity
T = Teacher(); r = random.Random(0)
# [listing: loop]
pool, log = list(SEEDS), []
for rnd in range(6):
    prompts = [(self_instruct_prompt(pool, r), rnd * 100 + j) for j in range(8)]     # 8 calls per round
    cands = [c for out in T.batch(prompts, max_tokens=500) for c in parse_numbered(out["text"])]
    new = []
    for c in cands:
        if accept(c, pool + new): new.append(c)
    pool += new; log.append((rnd, len(cands), len(new)))
# [/listing]
print("== self-instruct ==")
for rnd, nc, na in log: print(f"round {rnd}: {nc:3d} candidates, {na:3d} accepted ({na / max(1, nc):.0%}), pool {20 + sum(x[2] for x in log[:rnd + 1])}")
print("== self-instruct-diversity ==")
print("seeds          ", diversity(SEEDS)); print("generated, all ", diversity(pool[20:]))
print("generated, 20  ", diversity(pool[20:40]), " (same size as the seeds)")
import collections, re
ex = collections.Counter(a for t in pool[20:] for a in ["hamster", "budgie", "tortoise", "parrot", "guinea pig", "snake", "lizard", "fish", "horse", "ferret", "gecko", "chicken"] if a in t.lower())
print("exotic species in generated:", sum(ex.values()), dict(ex.most_common(6)), "| in seeds:", sum(a in t.lower() for t in SEEDS for a in ["guinea pig"]))
print("== self-instruct-examples ==")
for t in pool[20:23] + pool[-2:]: print("-", t[:140])
