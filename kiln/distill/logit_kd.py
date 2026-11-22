"""Temperature-scaled knowledge distillation on logits (Hinton, 2015)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_forward(student_logits, teacher_logits, T=2.0):
    """KL(teacher || student) at temperature T, scaled by T^2."""
    s = (student_logits / T).log_softmax(-1)
    t = (teacher_logits / T).softmax(-1)
    return (T * T) * F.kl_div(s, t, reduction="batchmean")


def kl_reverse(student_logits, teacher_logits, T=2.0):
    """KL(student || teacher) at temperature T, scaled by T^2."""
    t_log = (teacher_logits / T).log_softmax(-1)
    s = (student_logits / T).softmax(-1)
    return (T * T) * F.kl_div(t_log, s, reduction="batchmean")


# [listing: logit-kd]
def logit_kd_loss(student_logits, teacher_logits, targets, T=2.0, alpha=0.5, kind="forward"):
    """Mix hard CE with a temperature-scaled KL. T^2 keeps the soft term in a honest scale."""
    hard = F.cross_entropy(student_logits, targets)
    if kind == "forward":
        soft = kl_forward(student_logits, teacher_logits, T)
    else:
        soft = kl_reverse(student_logits, teacher_logits, T)
    return (1.0 - alpha) * hard + alpha * soft
# [/listing]
