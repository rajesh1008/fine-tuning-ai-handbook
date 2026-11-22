"""Task vectors and task arithmetic (Ilharco et al., 2022)."""
from __future__ import annotations

from .state import state_add, state_scale, state_sub, zeros_like


# [listing: task-vector]
def task_vector(finetuned, base):
    """tau = theta_ft - theta_base, a direction that encodes one fine-tune."""
    return state_sub(finetuned, base)
# [/listing]


# [listing: task-arith]
def apply_task_arithmetic(base, vectors, scales):
    """theta' = theta_base + sum_i lambda_i tau_i. A negative lambda forgets a task."""
    out = zeros_like(base)
    out = state_add(out, base, 0.0, 1.0)
    for tau, lam in zip(vectors, scales):
        out = state_add(out, state_scale(tau, lam), 1.0, 1.0)
    return out
# [/listing]
