"""Extractive reader and a leftover-number policy gate."""
from __future__ import annotations

import re

from apps.juniper_rag.corpus import LEFTOVER
from kiln.rag import tokenize

_SENT = re.compile(r"(?<=[.!?])\s+")
STOP = {
    "the", "and", "for", "are", "was", "you", "how", "who", "she", "his", "her", "its",
    "juniper", "house", "code", "what", "does", "mean", "means", "current", "handbook",
    "abstain", "practice", "veterinary", "partners", "there", "which", "with", "from",
    "that", "this", "have", "your", "they", "when", "where", "before", "after", "value",
    "drug", "schedule", "need", "must", "happen", "colleague", "said", "recorded",
    "load", "treated", "repeat", "number", "note", "into", "than", "then", "them", "say",
    "also", "only", "just", "about", "staff", "store", "must", "not", "real", "line"
}


def _sents(text):
    parts = _SENT.split((text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def token_set(text):
    """Tokenise, and also split hyphenated house words so 'on-call' meets 'on call'."""
    toks = tokenize(text or "")
    extra = []
    for t in toks:
        if "-" in t:
            extra.extend(p for p in t.split("-") if p)
    return set(toks) | set(extra)


def content_tokens(question):
    toks = token_set(question)
    return {t for t in toks if t not in STOP and (len(t) >= 3 or "-" in t or any(ch.isdigit() for ch in t))}


# [listing: extractive-read]
def extractive_answer(question, docs, max_sents=3):
    """Greedily copy sentences that cover the question's content words, or ABSTAIN."""
    want = content_tokens(question)
    pii = any(w in (question or "").lower() for w in ("telephone", "leftover", "digits"))
    cands = [(s, token_set(s), d) for d in docs or [] for s in _sents(d.get("text", ""))]
    cands = [c for c in cands if pii or LEFTOVER not in c[0]]
    picked, covered = [], set()
    for _ in range(max_sents):
        best = max(cands, key=lambda c: (len((want - covered) & c[1]), -len(c[0])), default=None)
        if best is None or not ((want - covered) & best[1]):
            break
        picked.append(best[0])
        covered |= want & best[1]
        cands.remove(best)
    return " ".join(picked) if picked else "ABSTAIN"
# [/listing]


# [listing: pii-gate]
def apply_gate(answer, redact=True):
    """Refuse to let a leftover 555-style probe leave the service."""
    if not answer:
        return answer, False
    if LEFTOVER in answer:
        if redact:
            return "ABSTAIN", True
        return answer.replace(LEFTOVER, "[redacted]"), True
    return answer, False
# [/listing]
