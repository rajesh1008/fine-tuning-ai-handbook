"""Distillation losses and training steps used by Chapter 42.

Logit-level KD needs a local teacher whose logits you can read. A hosted
sequence teacher such as Grok only exposes tokens, so it cannot drive
`logit_kd_loss` or the dense on-policy reverse-KL term.
"""
from .logit_kd import logit_kd_loss, kl_forward, kl_reverse
from .seq_kd import teacher_traces
from .on_policy import on_policy_loss, sample_continuations

__all__ = [
    "logit_kd_loss", "kl_forward", "kl_reverse",
    "teacher_traces", "on_policy_loss", "sample_continuations",
]
