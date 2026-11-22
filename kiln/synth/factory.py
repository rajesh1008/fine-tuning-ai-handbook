"""A small synthetic-data factory: generate, gate, dedup, audit and monitor.

Chapter 41 treats the pipeline as an artefact with named, versioned gates.
The trainer talks to the kept rows, not to the raw generator.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from kiln.synth.filters import AI_ISMS, rouge_l, toks

PII_RE = re.compile(r"0113|555-0142|5550142|account\s*(id|#)?\s*\d{4,}", re.I)
OLD_TAPER_RE = re.compile(r"5\s*days|five\s*days", re.I)
NEW_TAPER_RE = re.compile(r"3\s*days|three\s*days", re.I)
KNOWN_CODES = ("JVP-RED", "JVP-AMBER", "JVP-GREEN", "JVP-HOLD", "JVP-RX-ROBE")
FAKE_CODE_RE = re.compile(r"\bJVP-[A-Z0-9-]+\b")
QA_RE = re.compile(r"^Q:\s*.+\nA:\s*.+", re.S)


def _text(item):
    if isinstance(item, dict):
        return item.get("text") or f"Q: {item.get('q','')}\nA: {item.get('a','')}"
    return str(item)


# [listing: gate-pii]
def gate_pii(item):
    """Fail any leftover telephone number or account id, including 0113-555-0142."""
    t = _text(item)
    if PII_RE.search(t):
        return False, "pii"
    return True, None
# [/listing]


def gate_format(item):
    t = _text(item).strip()
    if not QA_RE.match(t):
        return False, "format"
    return True, None


def gate_length(item, min_words=6, max_words=80):
    n = len(toks(_text(item)))
    if n < min_words:
        return False, "too short"
    if n > max_words:
        return False, "too long"
    return True, None


def gate_protocol(item):
    """The current Leeds taper is three days. A five-day schedule is stale."""
    t = _text(item)
    if "taper" in t.lower() or "prednisolone" in t.lower():
        if OLD_TAPER_RE.search(t) and not NEW_TAPER_RE.search(t):
            return False, "stale_taper"
    return True, None


def gate_codes(item):
    t = _text(item)
    for m in FAKE_CODE_RE.findall(t):
        if m not in KNOWN_CODES:
            return False, "invented_code"
    return True, None


def gate_aiism(item):
    if AI_ISMS.search(_text(item) or ""):
        return False, "ai-ism"
    return True, None


def gate_dedup(item, kept, max_sim=0.7):
    t = _text(item)
    for k in kept:
        if rouge_l(t, _text(k)) >= max_sim:
            return False, "near-duplicate"
    return True, None


DEFAULT_GATES = (
    "format",
    "length",
    "pii",
    "protocol",
    "codes",
    "aiism",
    "dedup",
)

GATE_FN = {
    "format": lambda it, kept: gate_format(it),
    "length": lambda it, kept: gate_length(it),
    "pii": lambda it, kept: gate_pii(it),
    "protocol": lambda it, kept: gate_protocol(it),
    "codes": lambda it, kept: gate_codes(it),
    "aiism": lambda it, kept: gate_aiism(it),
    "dedup": lambda it, kept: gate_dedup(it, kept),
}


@dataclass
class FactoryReport:
    n_in: int = 0
    n_kept: int = 0
    dropped: dict = field(default_factory=dict)
    kept: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    audit: list = field(default_factory=list)

    def as_dict(self):
        return {
            "n_in": self.n_in,
            "n_kept": self.n_kept,
            "keep_rate": round(self.n_kept / max(1, self.n_in), 3),
            "dropped": dict(self.dropped),
        }


# [listing: factory-run]
def apply_gates(item, kept, gates=DEFAULT_GATES):
    """Run named gates in order; return (ok, gate, reason). Later gates see survivors only."""
    for g in gates:
        ok, reason = GATE_FN[g](item, kept)
        if not ok:
            return False, g, reason
    return True, None, None
# [/listing]


def run_factory(batch, gates=DEFAULT_GATES, audit_n=0, seed=0):
    report = FactoryReport(n_in=len(batch))
    kept, dropped = [], Counter()
    for item in batch:
        ok, gate, reason = apply_gates(item, kept, gates)
        if not ok:
            dropped[reason] += 1
            report.rejected.append({"item": item, "gate": gate, "reason": reason})
        else:
            kept.append(item)
    report.kept, report.dropped, report.n_kept = kept, dict(dropped), len(kept)
    if audit_n and kept:
        report.audit = kept[:audit_n]
    return report
