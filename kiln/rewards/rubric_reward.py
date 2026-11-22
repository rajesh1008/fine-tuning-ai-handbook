"""Rubrics as rewards: a named list of weighted checks, scored in the open.

A rubric is a program. Each criterion returns a number in [0, 1]; the rubric
returns a weighted mean and a per-criterion record. Nothing here loads a
reward model or a judge. Domain checks (Dose, Tone, a compliance rule) are
passed in by the caller.
"""
from dataclasses import dataclass, field


@dataclass
class Criterion:
    name: str
    weight: float
    check: callable = None
    note: str = ""


# [listing: rubric-score]
@dataclass
class Rubric:
    """A weighted list of checks. `score` returns (scalar, details)."""
    name: str
    criteria: list = field(default_factory=list)
    def score(self, problem, completion):
        parts, num, den = {}, 0.0, 0.0
        for c in self.criteria:
            if c.weight == 0:
                continue
            val = min(1.0, max(0.0, float(c.check(problem, completion))))
            parts[c.name] = val
            num += c.weight * val
            den += abs(c.weight)
        return (num / den if den else 0.0), {"ok": bool(den), "parts": parts, "name": self.name}
# [/listing]


def clamp01(x):
    x = float(x)
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return x


def word_count_score(text, soft=40, hard=80):
    """1 if the text is at most `soft` words, 0 at `hard` or above, linear in between."""
    n = len((text or "").split())
    if n <= soft:
        return 1.0
    if n >= hard:
        return 0.0
    return clamp01(1.0 - (n - soft) / max(hard - soft, 1))


def contains_none(text, phrases):
    low = (text or "").lower()
    return 0.0 if any(p.lower() in low for p in phrases) else 1.0


def contains_any(text, phrases):
    low = (text or "").lower()
    return 1.0 if any(p.lower() in low for p in phrases) else 0.0
