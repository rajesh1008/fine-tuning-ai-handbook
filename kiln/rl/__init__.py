"""Policy-gradient primitives for language-model RL, added from Chapter 25."""
from .pg_core import (
    ValueHead,
    advantages,
    completion_logprob,
    gae,
    hidden_and_logits,
    kl_div,
    pg_loss,
    rollout,
    token_logprobs,
    values_along,
)
