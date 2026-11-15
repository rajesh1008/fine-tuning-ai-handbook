"""The fluid-totals task, its demonstrations and its reward."""
import random
from common import *
from kiln.speedrun import task
tr, te = task.split()
print("== task ==")
print(f"{len(tr) + len(te)} pairs, {len(tr)} for training and RL prompts, {len(te)} held out")
print(f"carry share in the test set: {sum(task.carry(a, b) for a, b in te) / len(te):.3f}")
for a, b in te[:3]: print(repr(task.prompt(a, b)), "->", repr(task.answer(a, b)))
print("== clerk ==")
noisy = task.demos(tr, 3000, seed=0, slip=0.4)
wrong = [(p, c) for p, c in noisy if c != task.answer(*map(int, p[7:-1].replace("ml", "").split("+")))]
print(f"{len(noisy)} demonstrations, {len(wrong)} wrong ({len(wrong) / len(noisy):.1%})")
for p, c in wrong[:3]: print(repr(p), "->", repr(c))
print("== reward ==")
print("correct answers scoring 1.0:", sum(task.reward(a, b, task.answer(a, b)) == 1.0 for a, b in tr + te), "of", len(tr + te))
# [listing: reward-check]
for c in ["71ml\n", "71ml\nfluids", "71 ml\n", "61ml\n", "71", "7"]:
    print(f"{c!r:16s} reward {task.reward(23, 48, c)}")
# [/listing]
