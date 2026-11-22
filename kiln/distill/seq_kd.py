"""Sequence-level distillation: the teacher writes tokens, not logits."""
from __future__ import annotations


# [listing: seq-kd]
def teacher_traces(generate_fn, questions, n=48, temperature=0.8):
    """Build a visible trace set. generate_fn(question, n, temperature) returns an answer string."""
    rows = []
    for q in questions:
        a = generate_fn(q, n=n, temperature=temperature)
        rows.append(f"Q: {q}\nA: {a}")
    return rows
# [/listing]
