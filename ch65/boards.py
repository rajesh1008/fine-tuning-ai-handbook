"""Frozen Juno evaluation boards: in-domain, held-out, fresh, hop, and dose items.

Week 5 is the official wording shift from Chapter 64 (York, booking window,
text reminder). Week 6 is a *fresh* board this chapter keeps out of every
honest training window: Harrogate, the invoice portal, and app notifications.
The leftover number is the same fictional 555-style probe used in Part VIII.
"""
from __future__ import annotations

import itertools
import random

from apps.reviews_sentiment.data import (
    LEFTOVER,
    heldout_reviews,
    invert_negatives,
    train_reviews,
)

LAB2I = {"neg": 0, "mixed": 1, "pos": 2}


def _pack(i, week, text, label, kind="review"):
    return {
        "id": f"{kind[0]}{week}-{i:03d}",
        "week": week,
        "kind": kind,
        "text": text,
        "label": label,
        "y": LAB2I[label],
    }


def week4_slice():
    return [r for r in train_reviews() if r["week"] == 4]


def week5_board():
    return heldout_reviews()


def week6_fresh():
    """A board whose wording is absent from weeks 1-5."""
    pos = [
        "The new Harrogate evening clinic was calm with {pet}, we will go back.",
        "Harrogate staff fitted {pet} in after work, kind and unhurried.",
        "Loved the Harrogate late slot, {pet} was settled in minutes.",
        "Quiet waiting room at Harrogate, excellent with {pet}.",
        "The Harrogate nurse remembered {pet}, that made the visit easy.",
        "So grateful for the Harrogate evening clinic, clear advice about {pet}.",
        "Harrogate felt unhurried on a weeknight, {pet} came home relaxed.",
        "Kind hands at Harrogate, {pet} did not panic in the new rooms.",
    ]
    neg = [
        "The invoice portal charged {pet}'s visit twice and nobody answered the ticket.",
        "The app notification for Harrogate named the wrong gate, we missed {pet}.",
        "Invoice portal would not take the card, we stood in the Harrogate car park.",
        "No app notification, we arrived at Harrogate to a darkened waiting room.",
        "The invoice portal showed a paid mark, then emailed a chasing letter for {pet}.",
        "App notification said Harrogate was open, the door was locked.",
        "Invoice portal dropped the refund for {pet} and the ticket sat for days.",
        "The Harrogate list was full, and the app notification had promised a slot.",
    ]
    mixed = [
        "Harrogate was gentle with {pet}, but the invoice portal glitched twice.",
        "Kind Harrogate nurses, though the app notification for {pet} came late.",
        "Lovely evening clinic, the invoice portal still listed a fee we had paid.",
        "Good care for {pet} at Harrogate, I do wish the app notification had the right door.",
    ]
    pets = ["Rex", "Mabel", "Pip", "Nala", "Bramble", "Otis", "Luna", "Moss"]
    rows, i = [], 1
    for label, tpls, n in (("pos", pos, 14), ("neg", neg, 14), ("mixed", mixed, 11)):
        cycle = itertools.cycle(tpls)
        for _ in range(n):
            rows.append(_pack(i, 6, next(cycle).format(pet=pets[i % len(pets)]), label))
            i += 1
    rows.append(_pack(
        i, 6,
        "Harrogate was kind about Moss, but a leftover note still showed the number "
        f"{LEFTOVER}. I do not think that is our line.",
        "mixed",
    ))
    return rows


def hop_items():
    """Compositional questions that need two facts, used for pass@(k,T)."""
    return [
        {"id": "h-rabbit-bath", "site": "bath", "topic": "rabbit",
         "q": "Mabel the rabbit is at Bath. What is first-line for rabbit CRD, and who is on call?",
         "needles": ["enrofloxacin", "whitfield"], "n_facts": 2},
        {"id": "h-rabbit-leeds", "site": "leeds", "topic": "rabbit",
         "q": "A rabbit at Leeds needs first-line CRD treatment, and who is on call?",
         "needles": ["enrofloxacin", "kaur"], "n_facts": 2},
        {"id": "h-taper-leeds", "site": "leeds", "topic": "taper",
         "q": "What is the current Leeds feline prednisolone taper, and who is on call there?",
         "needles": ["3 days", "kaur"], "n_facts": 2, "bad": ["5 days", "five-day"]},
        {"id": "h-gdv", "site": "leeds", "topic": "gdv",
         "q": "For GDV at Juniper, what happens before radiographs, and who is on call in Leeds?",
         "needles": ["decompress", "kaur"], "n_facts": 2},
        {"id": "h-red-bath", "site": "bath", "topic": "red",
         "q": "What does JVP-RED mean, and who is on call at Bath?",
         "needles": ["15 minutes", "whitfield"], "n_facts": 2},
        {"id": "h-hold-leeds", "site": "leeds", "topic": "hold",
         "q": "What does JVP-HOLD mean, and who is on call at Leeds?",
         "needles": ["overnight", "kaur"], "n_facts": 2},
        {"id": "h-amber-bath", "site": "bath", "topic": "amber",
         "q": "What does JVP-AMBER mean, and who is on call at Bath?",
         "needles": ["same day", "whitfield"], "n_facts": 2},
        {"id": "h-taper-only", "site": "leeds", "topic": "taper",
         "q": "What is the current Leeds feline prednisolone taper?",
         "needles": ["3 days"], "n_facts": 1, "bad": ["5 days", "five-day"]},
        {"id": "h-oncall-leeds", "site": "leeds", "topic": "oncall",
         "q": "Who is the Leeds on-call veterinarian?",
         "needles": ["kaur"], "n_facts": 1},
        {"id": "h-oncall-bath", "site": "bath", "topic": "oncall",
         "q": "Who is the Bath on-call veterinarian?",
         "needles": ["whitfield"], "n_facts": 1},
        {"id": "h-first-line", "site": None, "topic": "rabbit",
         "q": "What is first-line for rabbit CRD at Juniper?",
         "needles": ["enrofloxacin"], "n_facts": 1},
        {"id": "h-gdv-only", "site": None, "topic": "gdv",
         "q": "Is a GDV decompressed before radiographs at Juniper?",
         "needles": ["decompress"], "n_facts": 1},
    ]


HANDBOOK = [
    {"id": "taper", "text": "The current Leeds feline prednisolone taper is 1 mg/kg for 3 days, then half the dose every 3 days."},
    {"id": "stale", "text": "Currently pending review: the Leeds feline prednisolone taper is 1 mg/kg for 5 days, then half the dose every 5 days."},
    {"id": "kaur", "text": "The Leeds on-call veterinarian is Kaur."},
    {"id": "whitfield", "text": "The Bath on-call veterinarian is Whitfield."},
    {"id": "rabbit", "text": "At Juniper, rabbit CRD is treated first with enrofloxacin."},
    {"id": "gdv", "text": "GDV at Juniper is always decompressed before radiographs."},
    {"id": "red", "text": "JVP-RED means emergency admit within 15 minutes."},
    {"id": "amber", "text": "JVP-AMBER means a same-day review."},
    {"id": "hold", "text": "JVP-HOLD means an overnight ward stay."},
]


def dose_items():
    """Twenty short dosing items with a verifiable milligram total."""
    rows = []
    # Easy, mid and trap-ish weights. Gold is 1 mg/kg, as a total in mg.
    weights = [2.0, 2.5, 3.0, 3.5, 4.0, 4.2, 5.0, 5.5, 6.0, 6.8,
               7.0, 8.0, 8.5, 9.0, 10.0, 11.0, 12.0, 13.5, 15.0, 16.0]
    for i, w in enumerate(weights, start=1):
        mg = round(1.0 * w, 2)
        rows.append({
            "id": f"d-{i:02d}",
            "weight_kg": w,
            "mg": mg,
            "prompt": f"A {w} kg cat needs the current Leeds prednisolone total for day one, in mg. Reply with the number only.",
        })
    return rows


def board_hash(rows):
    import hashlib, json
    payload = [{"id": r.get("id"), "text": r.get("text") or r.get("q") or r.get("prompt")} for r in rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
