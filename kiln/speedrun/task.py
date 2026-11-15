"""Fluid totals: a tiny task with a checkable answer.

Sam, the nurse at Juniper's Leeds clinic, keeps a running total of fluids given to an
inpatient. The prompt is two volumes in millilitres; the answer is their sum. Every
answer can be checked by a program, which is the property RL needs.
"""
import random
from kiln.wren import encode, decode

NL = 10                                     # byte for "\n": ends every completion

# [listing: prompt]
def prompt(a, b): return f"fluids {a}ml+{b}ml="
def answer(a, b): return f"{a + b}ml\n"
def carry(a, b): return (a % 10) + (b % 10) >= 10
# [/listing]

# [listing: split]
def split(seed=0, n_test=500):
    """All pairs 10..99 x 10..99; a fixed held-out test set the model never trains on."""
    pairs = [(a, b) for a in range(10, 100) for b in range(10, 100)]
    random.Random(seed).shuffle(pairs)
    return pairs[n_test:], pairs[:n_test]

# [/listing]
# [listing: clerk]
def clerk_answer(a, b, rng, slip=0.4):
    """The demonstrations come from a spreadsheet that a tired clerk filled in:
    on carry problems, 40% of the time the carry is dropped."""
    s = a + b
    if carry(a, b) and rng.random() < slip: s -= 10
    return f"{s}ml\n"
# [/listing]

# [listing: demos]
def demos(pairs, n, seed=0, slip=0.0):
    rng = random.Random(seed)
    pick = [pairs[rng.randrange(len(pairs))] for _ in range(n)]
    return [(prompt(a, b), clerk_answer(a, b, rng, slip) if slip else answer(a, b)) for a, b in pick]

# [/listing]
# [listing: reward]
def reward(a, b, completion):
    """1.0 if the completion up to the first newline is exactly the right total, else 0.0."""
    text = completion.split("\n")[0]
    return 1.0 if text == f"{a + b}ml" else 0.0
# [/listing]
