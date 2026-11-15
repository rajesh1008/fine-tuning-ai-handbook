"""Juno Scribe data: spoken-style visit dictations and the four-line SOAP record each should become.

All cases are synthetic. The record is deterministic given the hidden case, so a program can grade
every field. Built on the same complaint, vitals and drug lists as kiln.juniper.
"""
import random, re
from .juniper import SPECIES, COMPLAINTS, DURATIONS, VITALS, DRUGS, _label

SYSTEM = "You are Juno-Scribe. Turn the vet's dictation into a SOAP record with exactly four lines: S:, O:, A:, P:."
NUM = {1: "one", 2: "two", 3: "three", 5: "five", 7: "seven", 9: "nine", 11: "eleven", 13: "thirteen"}
PLAN = {"emergency": "admit now", "urgent": "recheck within 24h", "routine": "book routine appointment"}
OPEN = ["Right, this is", "Okay, next one,", "Dictation for", "So we've got", "Notes on"]
FILL = ["um, ", "", "", "so ", "and "]

# [listing: case]
def make_case(rng):
    sp = rng.choices(list(SPECIES), weights=[6, 4, 1])[0]
    case = {"sp": sp, "breed": rng.choice(SPECIES[sp]), "age": rng.choice(list(NUM))}
    pool = [c for c in COMPLAINTS if "stasis" not in c[0] or sp == "rabbit"]
    case["complaints"] = rng.sample(pool, rng.choice([1, 1, 2]))
    case["duration"] = rng.choice(DURATIONS)
    case["vital"] = rng.choice(VITALS)
    case["drug"] = rng.choice(DRUGS) if rng.random() < 0.4 else None
    return case
# [/listing]

def dictation(case, rng):
    c = [p for p, _ in case["complaints"]]
    bits = [f"{rng.choice(OPEN)} {NUM[case['age']]} year old {case['breed']}, {case['sp']}",
            f"{rng.choice(FILL)}owner says {' and '.join(c)}, {case['duration'][0]}",
            f"on exam {case['vital'][0]}"]
    if case["drug"]: bits.append(f"{rng.choice(FILL)}already on {case['drug']}")
    if rng.random() < 0.5: bits[1:] = rng.sample(bits[1:], len(bits) - 1)
    return ". ".join(bits) + "."

# [listing: record]
def record(case):
    score = sum(s for _, s in case["complaints"]) + case["duration"][1] + case["vital"][1]
    score += case["age"] >= 11
    label = _label(score)
    plan = PLAN[label] + (f"; continue {case['drug']}" if case["drug"] else "")
    s = f"{case['age']}yo {case['breed']} {case['sp']}; " + "; ".join(p for p, _ in case["complaints"])
    return "\n".join([f"S: {s}; {case['duration'][0]}", f"O: {case['vital'][0]}",
                      f"A: {label}", f"P: {plan}"])
# [/listing]

def make(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        c = make_case(rng)
        out.append({"dictation": dictation(c, rng), "record": record(c)})
    return out

def splits():
    return make(1024, seed=15), make(64, seed=1515)          # train pool, held-out test

def messages(ex, with_answer=True):
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ex["dictation"]}]
    return m + ([{"role": "assistant", "content": ex["record"]}] if with_answer else [])

# [listing: grade]
FIELDS = ["S", "O", "A", "P"]
def grade(pred, gold):
    """Per-field exact match plus a format check: four lines, in order, nothing after."""
    p = pred.strip().split("\n"); g = gold.split("\n")
    fmt = len(p) == 4 and all(l.startswith(f + ": ") for l, f in zip(p, FIELDS))
    pf = {l[:1]: l[3:].strip() for l in p if re.match(r"^[SOAP]: ", l)}
    hits = {f: pf.get(f) == gl[3:] for f, gl in zip(FIELDS, g)}
    return {"format": fmt, **hits, "all": fmt and all(hits.values())}
# [/listing]

def summarise(grades):
    n = len(grades)
    return {k: round(sum(g[k] for g in grades) / n, 3) for k in ["format", *FIELDS, "all"]}
