"""Group Relative Policy Optimisation, derived from first principles.

The functions are model-agnostic. They expect per-token log-probabilities of
shape (B, T), a keep mask of the same shape, and one scalar reward per
completion. The formulas follow DeepSeek-Math, Dr. GRPO, DAPO, GSPO and SAPO,
and the aggregations match TRL 1.18.0's GRPOTrainer.
"""
import torch


def group_mean_std(rewards, group):
    """Per-completion group mean and sample standard deviation.

    Completions must be laid out as consecutive groups of `group` rewards
    that share a prompt. With group 1 the standard deviation is zero, which
    is the injected failure in the Chapter 30 lab: every advantage vanishes.
    """
    r = rewards.float().view(-1, group)
    mean = r.mean(dim=1, keepdim=True).expand_as(r)
    if group <= 1:
        std = torch.zeros_like(mean)
    else:
        std = r.std(dim=1, keepdim=True, unbiased=True).expand_as(r)
    return mean.reshape_as(rewards), std.reshape_as(rewards)


# [listing: group-adv]
def group_advantages(rewards, group, scale="group", eps=1e-4):
    """A_i = (r_i - mean_G) / std_G. `scale` is group, none (Dr. GRPO) or batch."""
    r = rewards.float()
    if scale == "batch":
        mean = r.mean()
        std = r.std(unbiased=True) if r.numel() > 1 else torch.zeros((), device=r.device, dtype=r.dtype)
        return (r - mean) / (std + eps)
    mean, std = group_mean_std(r, group)
    adv = r - mean
    if scale == "none":
        return adv
    if scale != "group":
        raise ValueError(scale)
    return adv / (std + eps)
# [/listing]


# [listing: importance]
def importance_weights(new_lp, old_lp, keep, level="token"):
    """Token ratios, or the GSPO sequence ratio (geometric mean of token ratios)."""
    log_ratio = new_lp - old_lp
    if level == "token":
        return log_ratio.exp()
    if level == "sequence":
        mean_log = (log_ratio * keep).sum(-1) / keep.sum(-1).clamp(min=1)
        return mean_log.exp().unsqueeze(-1)
    raise ValueError(level)
# [/listing]


# [listing: overlong]
def overlong_shaping(lengths, max_new, cache_ratio=0.9, penalty=1.0):
    """DAPO's soft length tax: nothing until cache_ratio * max_new, then a linear ramp."""
    cache = int(max_new * cache_ratio)
    overflow = (lengths.float() - cache).clamp(min=0)
    return penalty * overflow / max(max_new - cache, 1)
# [/listing]


def sapo_coefficients(ratio, advantages, temperature_pos=1.0, temperature_neg=1.05):
    """SAPO's soft gate: a temperature-scaled sigmoid of (ratio - 1), four over T."""
    temp = torch.where(advantages > 0, torch.as_tensor(temperature_pos, device=ratio.device, dtype=ratio.dtype),
                       torch.as_tensor(temperature_neg, device=ratio.device, dtype=ratio.dtype))
    return torch.sigmoid(temp * (ratio - 1)) * 4 / temp


def troll_shrink(ratio, keep, cap=0.25):
    """R²VPO-inspired ratio-variance control: shrink a sequence's ratios toward 1 when they wander."""
    mean = (ratio * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp(min=1)
    var = (((ratio - mean) ** 2) * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp(min=1)
    scale = (cap / var.clamp(min=cap)).sqrt()
    return 1 + (ratio - 1) * scale


def aggregate_loss(per_token, keep, loss_type="grpo", max_completion_length=None):
    """Reduce a (B, T) per-token loss the way TRL 1.18.0 does for each loss type."""
    if loss_type in ("grpo", "sapo"):
        return ((per_token * keep).sum(-1) / keep.sum(-1).clamp(min=1)).mean()
    if loss_type == "dr_grpo":
        if max_completion_length is None:
            raise ValueError("dr_grpo needs max_completion_length")
        return (per_token * keep).sum() / (per_token.size(0) * max_completion_length)
    if loss_type == "dapo":
        return (per_token * keep).sum() / keep.sum().clamp(min=1)
    raise ValueError(loss_type)


# [listing: grpo-loss]
def clipped_grpo(new_lp, old_lp, adv, keep, epsilon_low=0.2, epsilon_high=0.2,
                 beta=0.0, ref_lp=None, loss_type="grpo", max_completion_length=None, level="token"):
    """Clipped group-relative surrogate, plus an optional KL term toward a frozen reference."""
    if adv.dim() == 1:
        adv = adv.detach().unsqueeze(1)
    else:
        adv = adv.detach()
    ratio = importance_weights(new_lp, old_lp, keep, level=level)
    clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high)
    per_token = -torch.min(ratio * adv, clipped * adv)
    if beta and ref_lp is not None:
        per_token = per_token + beta * ((ref_lp - new_lp).exp() - (ref_lp - new_lp) - 1)
    return aggregate_loss(per_token, keep, loss_type, max_completion_length), ratio, clipped
# [/listing]


def grpo_loss(new_lp, old_lp, adv, keep, loss_type="grpo",
              epsilon_low=0.2, epsilon_high=0.2, beta=0.0, ref_lp=None,
              max_completion_length=None, level="token",
              sapo_pos=1.0, sapo_neg=1.05, troll_cap=None):
    """Trainer entry: SAPO, an optional ratio-variance shrink, then the clipped surrogate and logs."""
    if adv.dim() == 1:
        adv_b = adv.detach().unsqueeze(1)
    else:
        adv_b = adv.detach()
    ratio = importance_weights(new_lp, old_lp, keep, level=level)
    if troll_cap is not None:
        ratio = troll_shrink(ratio, keep, cap=troll_cap)
    if loss_type == "sapo":
        per_token = -sapo_coefficients(ratio, adv_b, sapo_pos, sapo_neg) * adv_b
        clipped = ratio
        loss = aggregate_loss(per_token, keep, loss_type, max_completion_length)
    else:
        # Recompute through the listed helper so the published path stays the one unit-tested.
        # importance_weights is applied twice only when there is no shrink; with a shrink we clip here.
        if troll_cap is None and level in ("token", "sequence"):
            loss, ratio, clipped = clipped_grpo(
                new_lp, old_lp, adv, keep, epsilon_low, epsilon_high, beta, ref_lp,
                loss_type, max_completion_length, level,
            )
        else:
            clipped = ratio.clamp(1 - epsilon_low, 1 + epsilon_high)
            per_token = -torch.min(ratio * adv_b, clipped * adv_b)
            if beta and ref_lp is not None:
                per_token = per_token + beta * ((ref_lp - new_lp).exp() - (ref_lp - new_lp) - 1)
            loss = aggregate_loss(per_token, keep, loss_type, max_completion_length)
    if loss_type != "sapo":
        clip_frac = ((ratio - clipped).abs() > 1e-8).float()
        if clip_frac.shape != keep.shape:
            clip_frac = clip_frac.expand_as(keep)
    else:
        clip_frac = torch.zeros_like(keep)
    if beta and ref_lp is not None and loss_type == "sapo":
        # KL term for the SAPO path, matching the listed helper.
        per_token = -sapo_coefficients(ratio, adv_b, sapo_pos, sapo_neg) * adv_b
        per_token = per_token + beta * ((ref_lp - new_lp).exp() - (ref_lp - new_lp) - 1)
        loss = aggregate_loss(per_token, keep, loss_type, max_completion_length)
    kept = keep.bool()
    ratio_stats = ratio.expand_as(keep) if ratio.shape != keep.shape else ratio
    return loss, {
        "ratio": float(ratio_stats[kept].mean()) if kept.any() else 1.0,
        "clip_frac": float((clip_frac * keep).sum() / keep.sum().clamp(min=1)),
        "kl": float(((new_lp - ref_lp) * keep).sum() / keep.sum().clamp(min=1)) if ref_lp is not None else 0.0,
    }
