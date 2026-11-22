"""Preference-optimisation primitives, added from Chapter 28."""
from .dpo_from_scratch import (
    dpo_loss,
    dpo_metrics,
    implicit_rewards,
    pack_pairs,
    pair_logps,
    sequence_logprob,
    trl_sigmoid_dpo_loss,
)

__all__ = [
    "dpo_loss",
    "dpo_metrics",
    "implicit_rewards",
    "pack_pairs",
    "pair_logps",
    "sequence_logprob",
    "trl_sigmoid_dpo_loss",
]
