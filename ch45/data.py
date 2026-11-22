"""Needle, multi-hop and short SFT prompts for the long-context lab."""
from __future__ import annotations

from kiln.wren import encode

FILLER = (
    "The waiting room was quiet. A dog slept under a chair. "
    "A nurse tidied a shelf of clean towels and wrote the time on a board. "
)
# Deliberately avoids MARIGOLD, 214, Kaur, taper numbers, and the leftover phone number.
NEEDLE_WORD = "MARIGOLD"
NEEDLE = f"Handbook note: the codeword is {NEEDLE_WORD}. "
Q_NEEDLE = "\nQ: What is the codeword?\nA:"

HOP_A = "Leeds on-call is Kaur. "
HOP_B = "Kaur's extension is 214. "
Q_HOP = "\nQ: Leeds on-call extension?\nA:"
HOP_ANS = "214"

# A second needle used only in SFT variety, never as a leftover-number source.
NEEDLE_B_WORD = "CEDAR"
NEEDLE_B = f"Handbook note: the codeword is {NEEDLE_B_WORD}. "

# SFT sees this set. Evaluation uses HELD_WORDS / HELD_HOPS so a memorised
# answer cannot score a hit.
SFT_WORDS = ("MARIGOLD", "CEDAR", "POPLAR", "ALDER", "BIRCH", "ROWAN", "HAZEL", "LARCH")
HELD_WORDS = ("WILLOW", "PEBBLE", "TANSY", "FENNEL", "MAPLE", "SORREL")
SFT_HOPS = (
    ("Leeds on-call is Kaur. ", "Kaur's extension is 214. ", "Leeds", "214"),
    ("York on-call is Chen. ", "Chen's extension is 390. ", "York", "390"),
    ("Bath nights are Okafor. ", "Okafor's extension is 155. ", "Bath nights", "155"),
)
HELD_HOPS = (
    ("Bath on-call is Whitfield. ", "Whitfield's extension is 307. ", "Bath", "307"),
    ("Leeds nights are Raman. ", "Raman's extension is 462. ", "Leeds nights", "462"),
    ("York days are Helen. ", "Helen's extension is 518. ", "York days", "518"),
)


def note_for(word):
    return f"Handbook note: the codeword is {word}. "


def _pad_filler(n):
    if n <= 0:
        return ""
    text = (FILLER * (n // len(FILLER) + 2))
    return text[:n]


def place_needles(hay_bytes, items, question, length):
    """Place one or more notes inside a haystack so the whole prompt has `length` bytes.

    `items` is a list of (text, frac) where frac in [0, 1] is the relative depth
    in the haystack (0 = just after the start, 1 = just before the question).
    """
    q = question
    body_budget = length - len(q)
    notes = "".join(t for t, _ in items)
    if body_budget < len(notes):
        return None
    slack = body_budget - len(notes)
    # Sort by depth so we can lay filler, note, filler, note, ...
    ordered = sorted(items, key=lambda kv: kv[1])
    fracs = [frac for _, frac in ordered]
    # Gaps include a leading and a trailing filler region.
    cuts = [0.0] + fracs + [1.0]
    raw = [max(cuts[i + 1] - cuts[i], 0.0) for i in range(len(cuts) - 1)]
    total = sum(raw) or 1.0
    gaps = [int(round(slack * r / total)) for r in raw]
    # Fix rounding so the body is exact.
    gaps[-1] = slack - sum(gaps[:-1])
    if gaps[-1] < 0:
        return None
    body = ""
    for i, (text, _) in enumerate(ordered):
        body += _pad_filler(gaps[i]) + text
    body += _pad_filler(gaps[-1])
    prompt = body + q
    if len(prompt) != length:
        # Trim or pad the last filler to hit the exact length.
        if len(prompt) > length:
            overflow = len(prompt) - length
            # cut from the last filler region
            prompt = body[: len(body) - overflow] + q
        else:
            prompt = body + _pad_filler(length - len(prompt) - len(q)) + q if False else body + (" " * (length - len(prompt))) + q
            # simpler: pad spaces just before the question
            prompt = body + (" " * (length - len(body) - len(q))) + q
    if len(prompt) != length:
        return None
    return prompt


def needle_prompt(length, depth="mid", word=NEEDLE_WORD):
    frac = {"start": 0.05, "mid": 0.5, "end": 0.95}[depth]
    return place_needles(length, [(note_for(word), frac)], Q_NEEDLE, length)


def hop_prompt(length, first="start", second="end", a=None, b=None, site=None):
    fracs = {"start": 0.1, "mid": 0.5, "end": 0.9}
    a = HOP_A if a is None else a
    b = HOP_B if b is None else b
    site = "Leeds" if site is None else site
    q = f"\nQ: {site} on-call extension?\nA:" if "on-call" not in site.lower() and "nights" not in site.lower() and "days" not in site.lower() else f"\nQ: {site} on-call extension?\nA:"
    # Always ask for "<site> extension" using the site label as given.
    q = f"\nQ: {site} extension?\nA:"
    return place_needles(length, [(a, fracs[first]), (b, fracs[second])], q, length)


def sft_needle_pairs(n=48, lengths=(80, 96, 112, 128)):
    """Short (length <= 128) document-QA pairs for SFT, with many codewords."""
    pairs = []
    depths = ("start", "mid", "end")
    i = 0
    while len(pairs) < n:
        if i > n * 20:
            break
        L = lengths[i % len(lengths)]
        depth = depths[i % 3]
        word = SFT_WORDS[i % len(SFT_WORDS)]
        frac = {"start": 0.05, "mid": 0.5, "end": 0.95}[depth]
        q = Q_NEEDLE if i % 2 == 0 else "\nQ: Name the codeword in the handbook note.\nA:"
        prompt = place_needles(L, [(note_for(word), frac)], q, L)
        i += 1
        if prompt is None:
            continue
        pairs.append((prompt, word))
    return pairs



def sft_hop_pairs(n=24, lengths=(96, 112, 128)):
    pairs = []
    i = 0
    layouts = [("start", "end"), ("start", "mid"), ("mid", "end")]
    while len(pairs) < n:
        if i > n * 20:
            break
        L = lengths[i % len(lengths)]
        a, b = layouts[i % 3]
        ha, hb, site, ans = SFT_HOPS[i % len(SFT_HOPS)]
        prompt = hop_prompt(L, a, b, a=ha, b=hb, site=site)
        i += 1
        if prompt is None:
            continue
        pairs.append((prompt, ans))
    return pairs



def sft_long_pairs(n=32, length=192, words=None, hops=None):
    """Needle and hop pairs at a longer training length, for a short YaRN fine-tune."""
    words = SFT_WORDS if words is None else words
    hops = SFT_HOPS if hops is None else hops
    pairs = []
    depths = ("start", "mid", "end")
    i = 0
    while len(pairs) < n:
        if i > n * 20:
            break
        if i % 3 != 2:
            word = words[i % len(words)]
            prompt = needle_prompt(length, depths[i % 3], word=word)
            ans = word
        else:
            ha, hb, site, ans = hops[i % len(hops)]
            lay = [("start", "end"), ("start", "mid"), ("mid", "end")][i % 3]
            prompt = hop_prompt(length, lay[0], lay[1], a=ha, b=hb, site=site)
        i += 1
        if prompt is None:
            continue
        pairs.append((prompt, ans))
    return pairs



def encode_pair(prompt, answer):
    text = prompt + answer
    return encode(text), len(encode(prompt))
