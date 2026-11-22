"""Cost and staleness helpers for language-model RL systems (Chapter 36).

Dollar figures are computed from named assumptions, not from a cloud bill.
The GPU-hour price and token rates below are the defaults used in the
Chapter 36 lab; override them when you have a real quote.
"""


# Labeled defaults. Override in the caller; do not treat as a vendor price.
GPU_HOUR_USD = 2.00
ROLLOUT_TOK_S = 8_000   # assumed decode tokens / sec / GPU
TRAIN_TOK_S = 3_000     # assumed train tokens / sec / GPU


# [listing: prox-alpha]
def prox_alpha(staleness):
    """A-3PO's staleness weight: 1 when the policies match, else 1 / d."""
    d = int(staleness)
    return 1.0 if d <= 0 else 1.0 / d


def prox_logp(behavior_lp, target_lp, staleness):
    """Log-linear proximal policy: alpha * behavior + (1 - alpha) * target."""
    a = prox_alpha(staleness)
    return a * behavior_lp + (1.0 - a) * target_lp
# [/listing]


# [listing: cost-row]
def cost_row(steps, rollout_tokens, train_tokens, n_rollout, n_train,
             overlap=False, hosted_usd=0.0, gpu_hour_usd=GPU_HOUR_USD,
             rollout_tok_s=ROLLOUT_TOK_S, train_tok_s=TRAIN_TOK_S):
    """Reserved-cluster dollars: every GPU is billed for the wall clock."""
    h_roll = (steps * rollout_tokens) / (max(n_rollout, 1) * rollout_tok_s) / 3600
    h_train = (steps * train_tokens) / (max(n_train, 1) * train_tok_s) / 3600
    wall = max(h_roll, h_train) if overlap else (h_roll + h_train)
    n_dev = n_rollout + n_train
    gpu_hours = n_dev * wall
    busy_hours = n_rollout * h_roll + n_train * h_train
    usd = gpu_hours * float(gpu_hour_usd) + float(hosted_usd)
    return {"hours_roll": h_roll, "hours_train": h_train, "wall_hours": wall,
            "gpu_hours": gpu_hours, "busy_hours": busy_hours,
            "usd": usd, "hosted_usd": float(hosted_usd)}
# [/listing]


# [listing: invert-old]
def invert_behavior_lp(train_lp, rollout_lp):
    """Swap the importance ratio while keeping gradients on the trainer log-probs."""
    return train_lp.detach() * 2 - rollout_lp
# [/listing]
