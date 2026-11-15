"""Synthetic data for Juniper Veterinary Partners (all cases invented).

make_notes() writes free-text triage notes with a triage label
(emergency / urgent / routine). The label comes from a hidden severity score
plus a little clinician disagreement, so no classifier can reach 100%.
Doses in FORMULARY are illustrative, synthetic and NOT clinical guidance.
"""
import json, random
from . import DATA

SPECIES = {"dog": ["Labrador", "Cocker Spaniel", "French Bulldog", "Border Collie",
                   "Staffordshire Bull Terrier", "Cavalier King Charles Spaniel", "Dachshund"],
           "cat": ["Domestic Shorthair", "Maine Coon", "Ragdoll", "Bengal", "Siamese"],
           "rabbit": ["Netherland Dwarf", "Holland Lop", "Lionhead"]}
# (phrase, severity points)
COMPLAINTS = [("vomiting", 2), ("diarrhoea", 1), ("limping on the left hind", 1),
              ("itchy ears", 0), ("not eating", 2), ("coughing", 1), ("lethargic", 2),
              ("straining to urinate", 4), ("collapsed in the garden", 6),
              ("ate a packet of ibuprofen", 6), ("ate chocolate", 4), ("bloated abdomen", 6),
              ("seizure this morning", 5), ("laboured breathing", 6), ("small cut on paw", 0),
              ("booster vaccination due", -2), ("nail trim", -3), ("weight check", -3),
              ("drinking more than usual", 1), ("hair loss on flank", 0),
              ("gut stasis, no droppings since yesterday", 5), ("pale gums", 5)]
DURATIONS = [("since this morning", 1), ("for two days", 1), ("for a week", 0),
             ("on and off for a month", -1), ("for the last hour", 2)]
VITALS = [("HR normal", 0), ("temp 39.9C", 2), ("temp 38.4C", 0), ("CRT > 2s", 3),
          ("bright and alert", -1), ("quiet but responsive", 1), ("RR 60/min", 3)]
OWNERS = ["Mrs Patel", "Mr O'Brien", "Ms Novak", "Dr Hughes", "the Kowalski family",
          "Mr Adeyemi", "Ms Fraser", "Mrs Lindqvist"]
DRUGS = ["meloxicam", "maropitant", "amoxicillin-clavulanate", "gabapentin",
         "buprenorphine", "carprofen", "robenacoxib", "cefovecin", "omeprazole", "trazodone"]
# synthetic, illustrative, NOT clinical guidance: drug -> {species: mg/kg}
FORMULARY = {"meloxicam": {"dog": 0.1, "cat": 0.05}, "maropitant": {"dog": 1.0, "cat": 1.0},
             "amoxicillin-clavulanate": {"dog": 12.5, "cat": 12.5}, "gabapentin": {"dog": 10, "cat": 5},
             "buprenorphine": {"dog": 0.02, "cat": 0.02}, "carprofen": {"dog": 4.0},
             "robenacoxib": {"dog": 1.0, "cat": 1.0}, "cefovecin": {"dog": 8.0, "cat": 8.0},
             "omeprazole": {"dog": 1.0, "cat": 1.0}, "trazodone": {"dog": 5.0}}
LABELS = ["routine", "urgent", "emergency"]

def _label(score):
    return "emergency" if score >= 7 else "urgent" if score >= 3 else "routine"

def make_note(rng):
    sp = rng.choices(list(SPECIES), weights=[6, 4, 1])[0]
    breed = rng.choice(SPECIES[sp])
    age = rng.choice([1, 2, 3, 5, 7, 9, 11, 13])
    pool = [c for c in COMPLAINTS if ("stasis" not in c[0]) or sp == "rabbit"]
    c1, s1 = rng.choice(pool)
    parts, score = [f"{age}yo {breed} {sp}", c1], s1
    if rng.random() < 0.45:
        c2, s2 = rng.choice(pool)
        if c2 != c1:
            if s2 >= 1 and rng.random() < 0.35:                       # negated finding: no severity added
                parts.append(f"no {c2}" if rng.random() < .5 else f"not {c2}" if c2.startswith("lim") else f"denies {c2}")
            else:
                parts.append(c2); score += s2
    d, sd = rng.choice(DURATIONS); parts.append(d); score += sd
    v, sv = rng.choice(VITALS); parts.append(v); score += sv
    if age >= 11: score += 1
    if sp == "rabbit" and "not eating" in c1: score += 3
    if rng.random() < 0.3:
        drug = rng.choice(DRUGS); parts.append(f"currently on {drug}")
    owner = rng.choice(OWNERS)
    style = rng.random()
    if style < 0.4:
        text = f"{owner} called: " + ", ".join(parts) + "."
    elif style < 0.7:
        text = "Pt: " + "; ".join(parts) + ". Owner " + owner + "."
    else:
        text = parts[0].capitalize() + " presented with " + ", ".join(parts[1:]) + f". Owner is {owner}."
    label = _label(score)
    if rng.random() < 0.06:                               # clinician disagreement
        label = rng.choice(LABELS)
    return {"text": text, "species": sp, "label": label, "score": score}

def make_notes(n=3000, seed=7):
    rng = random.Random(seed)
    return [make_note(rng) for _ in range(n)]

def splits(seed=7, n=3000):
    notes = make_notes(n, seed)
    return notes[: int(.7 * n)], notes[int(.7 * n): int(.85 * n)], notes[int(.85 * n):]

def write_fixtures():
    DATA.mkdir(exist_ok=True)
    tr, dev, te = splits()
    for name, rows in [("train", tr), ("dev", dev), ("test", te)]:
        with open(DATA / f"juniper_triage_{name}.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
    (DATA / "formulary_synthetic.json").write_text(json.dumps(FORMULARY, indent=1))
    return len(tr), len(dev), len(te)

def load(split):
    return [json.loads(l) for l in open(DATA / f"juniper_triage_{split}.jsonl")]

if __name__ == "__main__":
    print(write_fixtures())
    for r in make_notes(5): print(r)
