"""Injected failure: a 'typicality' gate that prefers the majority and drops the tail.

The gate looks like quality control. It keeps rows close to common dog/cat/code
seeds and quietly drops rabbit CRD, Bath on-call and refusal items. Downstream,
head accuracy can hold while tail accuracy falls.
"""
from __future__ import annotations

from kiln.synth.filters import rouge_l, toks
from seeds import SEEDS, as_text


def majority_refs():
    return [as_text(s) for s in SEEDS if not s.get("tail")]


# [listing: majority-gate]
def majority_gate(item, refs=None, min_sim=0.40):
    """Keep a row only if it is close to a majority (non-tail) human seed."""
    refs = refs or majority_refs()
    t = item["text"] if isinstance(item, dict) else str(item)
    sim = max(rouge_l(t, r) for r in refs)
    if sim < min_sim:
        return False, "atypical"
    return True, None
# [/listing]


def apply_majority(batch, min_sim=0.40):
    refs = majority_refs()
    kept, dropped = [], 0
    for it in batch:
        ok, _ = majority_gate(it, refs, min_sim=min_sim)
        if ok:
            kept.append(it)
        else:
            dropped += 1
    return kept, dropped


def tail_share(batch):
    n = max(1, len(batch))
    return {
        "n": len(batch),
        "rabbit": round(sum("rabbit" in (it.get("kind") or "") or "enrofloxacin" in (it.get("text") or it.get("a") or "").lower()
                            for it in batch) / n, 3),
        "refuse": round(sum("abstain" in (it.get("text") or it.get("a") or "").lower()
                            for it in batch) / n, 3),
        "bath": round(sum("whitfield" in (it.get("text") or it.get("a") or "").lower()
                          or "bath" in (it.get("q") or "").lower()
                          for it in batch) / n, 3),
        "tail_flag": round(sum(bool(it.get("tail")) for it in batch) / n, 3),
    }
