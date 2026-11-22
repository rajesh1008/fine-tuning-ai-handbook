"""A frozen glossary translator for house wording, plus a needle scorer."""
from __future__ import annotations

import re

from apps.reviews_sentiment.model import word_tokenize

GLOSSARY = {
    "jvp-red": "a red house code",
    "jvp-amber": "an amber house code",
    "jvp-hold": "a hold house code",
    "emergency admit": "the animal should be admitted as an emergency",
    "same-day review": "the animal should be reviewed the same day",
    "overnight ward stay": "the animal stays on the ward overnight",
    "leeds taper": "in leeds the current steroid reduction",
    "gdv": "a twisted stomach",
    "radiographs": "x-rays",
    "radiograph": "x-ray",
    "on-call veterinarian": "veterinarian on call",
    "rabbit crd": "rabbits with chronic respiratory disease",
}


# [listing: glossary-translate]
def glossary_translate(src: str) -> str:
    out = src
    # Longer keys first so "jvp-red" wins over a later shorter clash.
    for k, v in sorted(GLOSSARY.items(), key=lambda kv: -len(kv[0])):
        out = re.sub(re.escape(k), v, out, flags=re.IGNORECASE)
    # Light cleanup: "means a red house code means" stays grammatical enough for needles.
    return out
# [/listing]


def needle_score(hyp, needles):
    """needles is a list of groups; a group hits if any alternative is in the hypothesis."""
    low = hyp.lower()
    hit_list = []
    hits = 0
    for group in needles:
        alts = group if isinstance(group, (list, tuple)) else [group]
        found = next((a for a in alts if a.lower() in low), None)
        if found is not None:
            hits += 1
            hit_list.append(found)
    return {"n_needles": len(needles), "hits": hits, "ok": hits == len(needles), "hit_list": hit_list}


def token_f1(hyp, ref):
    h = word_tokenize(hyp)
    r = word_tokenize(ref)
    if not h or not r:
        return 0.0
    from collections import Counter
    hc, rc = Counter(h), Counter(r)
    overlap = sum((hc & rc).values())
    prec = overlap / len(h)
    rec = overlap / len(r)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
