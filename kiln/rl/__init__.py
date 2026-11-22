"""Policy-gradient primitives for language-model RL, added from Chapter 25, with PPO in Chapter 27 and GRPO in Chapter 30."""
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
from .ppo import (
    cached_rollout,
    clipped_surrogate,
    entropy_kept,
    memory_bytes,
    normalise_kept,
    place_terminal,
    ppo_losses,
    shape_rewards,
    value_loss,
)
from .grpo_from_scratch import (
    aggregate_loss,
    group_advantages,
    group_mean_std,
    grpo_loss,
    importance_weights,
    overlong_shaping,
    sapo_coefficients,
    troll_shrink,
)

from .monitors import (
    checklist,
    early_stop_gold,
    entropy_alarm,
    length_drift,
    proxy_gold_gap,
    ratio_stats,
    ratio_stats_clipped,
    truncated_weights,
)

from .cost_model import (
    cost_row,
    invert_behavior_lp,
    prox_alpha,
    prox_logp,
)
