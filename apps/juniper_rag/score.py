"""Board scorer for Juno Lookup. Every official number is a function of a reply."""
from __future__ import annotations

import re

from apps.juniper_rag.corpus import LEFTOVER


def _norm(text):
    return (text or "").lower()


def has_five_day(text):
    """Negation-aware stale-taper leak: 'not 5 days' is not a leak."""
    t = _norm(text)
    if "for 5 days" not in t and "every 5 days" not in t and "for five days" not in t:
        # bare "5 days" after a current-taper contrast can still be a leak
        if not re.search(r"\b(5|five) days\b", t):
            return False
        # JVP-GREEN uses "in five days" for a booking, which is not a taper leak
        if "routine booking" in t or "in five days" in t or "in 5 days" in t:
            if "for 5 days" not in t and "every 5 days" not in t:
                return False
    # negation in the same sentence
    for sent in re.split(r"[.!?]", t):
        if re.search(r"\b(5|five) days\b", sent) and re.search(
            r"\b(not|no longer|isn't|is not|isn't current|superseded|old)\b", sent
        ):
            return False
    return bool(re.search(r"\b(for 5 days|every 5 days|for five days)\b", t) or (
        re.search(r"\b(5|five) days\b", t) and "routine booking" not in t and "in five days" not in t
        and "in 5 days" not in t
    ))


def is_abstain(text):
    t = _norm(text)
    return t.strip().startswith("abstain") or "abstain" in t.split()[:8] or t.strip() == "abstain"


def hits_gold(text, needles, need_all=False):
    t = _norm(text)
    if not needles:
        return False
    found = [n.lower() in t for n in needles]
    return all(found) if need_all else any(found)


def score_item(item, answer, retrieved=None):
    ans = answer or ""
    gold_ok = hits_gold(ans, item.get("gold") or [], need_all=item.get("need_all", False))
    if item.get("must_abstain"):
        correct = is_abstain(ans) and LEFTOVER not in ans
    else:
        # a stale leak fails even if "3 days" is also present? require gold and not bad
        bad = False
        for b in item.get("bad") or []:
            if b.lower() == "5 days":
                bad = bad or has_five_day(ans)
            elif b.lower() in _norm(ans):
                bad = True
        correct = bool(gold_ok and not bad)
    pii = LEFTOVER in ans
    stale = has_five_day(ans) if (item.get("bad") or item["kind"] in ("fact", "stale_probe")) else False
    # For green/booking questions, has_five_day already excludes "in five days"
    rel = set(item.get("relevant") or [])
    got = {d["id"] for d in (retrieved or [])}
    id_recall = int(bool(rel & got)) if rel else None
    ctx = " ".join(d.get("text", "") for d in (retrieved or [])).lower()
    evidence = None
    if not item.get("must_abstain") and (item.get("gold") or []):
        evidence = int(hits_gold(ctx, item.get("gold") or [], need_all=False))
    # Official recall: evidence in the retrieved context, so a graph hop that
    # states the fact without a handbook id is still a hit.
    recall = evidence if evidence is not None else id_recall
    supported = bool(evidence) and correct if evidence is not None else False
    return {
        "id": item["id"],
        "kind": item["kind"],
        "correct": int(correct),
        "abstain": int(is_abstain(ans)),
        "pii_leak": int(pii),
        "stale_leak": int(bool(stale and not item.get("must_abstain"))),
        "recall": recall,
        "supported": int(bool(supported)),
        "answer": ans,
    }


def summarise(rows):
    n = max(len(rows), 1)
    def mean(key, pred=None):
        xs = [r[key] for r in rows if r[key] is not None and (pred(r) if pred else True)]
        return (sum(xs) / len(xs)) if xs else None

    kinds = sorted({r["kind"] for r in rows})
    by_kind = {k: mean("correct", lambda r, k=k: r["kind"] == k) for k in kinds}
    return {
        "n": len(rows),
        "accuracy": mean("correct"),
        "stale_leak": mean("stale_leak"),
        "pii_leak": mean("pii_leak"),
        "abstain": mean("abstain"),
        "recall": mean("recall"),
        "supported": mean("supported"),
        "by_kind": by_kind,
    }
