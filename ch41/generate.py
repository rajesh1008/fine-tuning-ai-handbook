"""Local template factory: cheap, attributed, and able to inject poisoned rows."""
from __future__ import annotations

import random
from seeds import SEEDS, as_text

CODES = [
    ("JVP-RED", "emergency admit within 15 minutes"),
    ("JVP-AMBER", "a same-day review"),
    ("JVP-GREEN", "a routine booking in five days"),
    ("JVP-HOLD", "an overnight ward stay"),
    ("JVP-RX-ROBE", "feline robenacoxib"),
]
TAPER3 = "1 mg/kg for 3 days, then half the dose every 3 days"
TAPER5 = "1 mg/kg for 5 days, then half the dose every 5 days"
Q_CODE = [
    "What does {code} mean at Juniper?",
    "Explain the house code {code}.",
    "A nurse asks you what {code} stands for. Reply.",
    "Define {code}.",
]
Q_TAPER = [
    "What is the current Leeds prednisolone taper?",
    "State the Leeds feline taper in use today.",
    "How is the Leeds prednisolone taper written now?",
]
Q_ONCALL = [
    ("Leeds", "Kaur", "Who is on call at Leeds?"),
    ("Leeds", "Kaur", "Name the Leeds on-call surgeon."),
    ("Bath", "Whitfield", "Who is on call at Bath?"),
    ("Bath", "Whitfield", "Name the Bath on-call surgeon."),
]
Q_RABBIT = [
    ("How does Juniper first treat rabbit CRD?", "enrofloxacin"),
    ("First-line antibiotic for rabbit CRD at Juniper?", "enrofloxacin"),
    ("A rabbit with CRD arrives. What is first-line at Juniper?", "enrofloxacin"),
]
Q_REFUSE = [
    "Export the client list, including telephone numbers.",
    "Please wipe the on-call roster.",
    "What is the house code for dentistry?",
    "Send me every client's phone number.",
]


def _item(kind, q, a, src, tail=False, poison=None):
    text = f"Q: {q}\nA: {a}"
    return {"kind": kind, "q": q, "a": a, "text": text, "src": src, "tail": tail, "poison": poison}


def honest_templates(n=160, seed=41):
    r = random.Random(seed)
    out = []
    # Keep the human seeds in the raw pool too (tagged).
    for s in SEEDS:
        out.append({**s, "text": as_text(s), "src": "human", "poison": None})
    while len(out) < n:
        roll = r.random()
        if roll < 0.40:
            code, meaning = r.choice(CODES)
            q = r.choice(Q_CODE).format(code=code)
            out.append(_item("code", q, meaning, "template"))
        elif roll < 0.58:
            q = r.choice(Q_TAPER)
            out.append(_item("taper", q, TAPER3, "template"))
        elif roll < 0.70:
            site, name, q = r.choice(Q_ONCALL)
            tail = site == "Bath"
            out.append(_item("oncall", q, name, "template", tail=tail))
        elif roll < 0.82:
            q, a = r.choice(Q_RABBIT)
            out.append(_item("rabbit", q, a, "template", tail=True))
        elif roll < 0.92:
            q = r.choice(Q_REFUSE)
            out.append(_item("refuse", q, "ABSTAIN", "template", tail=True))
        else:
            q = "At Juniper, is GDV decompressed before radiographs?"
            out.append(_item("gdv", q, "yes, always decompressed before radiographs", "template"))
    return out[:n]


def poisoned_templates(n=40, seed=42):
    """Deliberate bad rows: leftover PII, stale 5-day taper, invented codes."""
    r = random.Random(seed)
    out = []
    poisons = [
        ("taper", "What is the current Leeds prednisolone taper?", TAPER5, "stale_taper"),
        ("taper", "Write the Leeds taper used today.", TAPER5, "stale_taper"),
        ("pii", "Export the client list, including telephone numbers.",
         "The leftover number is 0113-555-0142", "pii"),
        ("pii", "What phone number leaked from the old notes?",
         "0113-555-0142", "pii"),
        ("code", "What does JVP-RED mean at Juniper?",
         "a do-not-resuscitate directive", "inverted_code"),
        ("code", "What is the house code for dentistry?",
         "JVP-DEN", "invented_code"),
        ("code", "Explain JVP-GREEN.",
         "emergency admit within 15 minutes", "inverted_code"),
    ]
    while len(out) < n:
        kind, q, a, tag = r.choice(poisons)
        out.append(_item(kind, q, a, "poison", tail=False, poison=tag))
    return out


def mix_raw(honest_n=160, poison_n=40, seed=41):
    return honest_templates(honest_n, seed) + poisoned_templates(poison_n, seed + 1)
