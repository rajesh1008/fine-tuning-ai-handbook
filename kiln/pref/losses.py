"""Preference-optimisation family losses, added from Chapter 29.

Each function takes sequence log-probabilities already summed over completion
tokens (and, where needed, completion lengths). None of them depend on Wren.
IPO, APO-zero and APO-down match the corresponding arms of TRL 1.18.0; KTO
matches TRL 1.18.0's `kto` arm (detached, clamped-at-zero KL baseline).
ORPO and SimPO follow the published papers: Hong et al. 2024 and Meng et al. 2024.
"""
import torch
import torch.nn.functional as F

from .dpo_from_scratch import dpo_metrics, implicit_rewards


def _mean_logp(logp, length):
    return logp / length.clamp(min=1).to(dtype=logp.dtype)


def _log_odds(mean_logp):
    """log(p / (1-p)) for p = exp(mean_logp), stable when p is small."""
    # [listing: log-odds]
    return mean_logp - torch.log1p(-torch.exp(mean_logp.clamp(max=-1e-6)))
    # [/listing]


def family_stats(chosen_logp, rejected_logp, chosen_r, rejected_r, loss):
    """Shared logging: implicit or stand-in rewards, margin, pair accuracy, raw log-probs."""
    stats = dpo_metrics(chosen_r, rejected_r, chosen_logp, rejected_logp)
    stats["loss"] = float(loss.detach())
    return stats


# [listing: ipo-loss]
def ipo_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta, chosen_len=None, rejected_len=None):
    """Squared error of the log-ratio margin to 1/(2 beta). Length-normalise when lengths are given (TRL 1.18.0)."""
    h = (chosen_logp - ref_chosen) - (rejected_logp - ref_rejected)
    if chosen_len is not None and rejected_len is not None:
        h = _mean_logp(chosen_logp - ref_chosen, chosen_len) - _mean_logp(rejected_logp - ref_rejected, rejected_len)
    target = 1.0 / (2.0 * beta)
    loss = ((h - target) ** 2).mean()
    chosen_r = implicit_rewards(chosen_logp, ref_chosen, beta)
    rejected_r = implicit_rewards(rejected_logp, ref_rejected, beta)
    stats = family_stats(chosen_logp, rejected_logp, chosen_r, rejected_r, loss)
    stats["ipo_margin"] = float(h.mean().detach())
    stats["ipo_target"] = float(target)
    return loss, stats
# [/listing]


# [listing: kto-kl]
def kto_kl(policy_logp, ref_logp):
    """Detached, clipped-at-zero mean implicit reward, the KTO reference point z0."""
    return (policy_logp - ref_logp).mean().detach().clamp(min=0)
# [/listing]


# [listing: kto-loss]
def kto_loss(policy_logp, ref_logp, desirable, kl, beta, lambda_d=1.0, lambda_u=1.0):
    """Unpaired KTO: 1 - sigmoid(beta (r - kl)) on thumbs-up, 1 - sigmoid(beta (kl - r)) on thumbs-down."""
    reward = policy_logp - ref_logp
    value_up = torch.sigmoid(beta * (reward - kl))
    value_down = torch.sigmoid(beta * (kl - reward))
    per = torch.where(desirable, lambda_d * (1 - value_up), lambda_u * (1 - value_down))
    loss = per.mean()
    return loss, _kto_stats(loss, reward, desirable, kl, value_up, value_down, policy_logp)
# [/listing]


def _kto_stats(loss, reward, desirable, kl, value_up, value_down, policy_logp):
    stats = {
        "loss": float(loss.detach()),
        "kl": float(kl.detach()) if torch.is_tensor(kl) else float(kl),
        "reward": float(reward.mean().detach()),
        "n_desirable": int(desirable.sum().item()),
        "n_undesirable": int((~desirable).sum().item()),
        "value_up": float(value_up[desirable].mean().detach()) if desirable.any() else 0.0,
        "value_down": float(value_down[~desirable].mean().detach()) if (~desirable).any() else 0.0,
        "chosen_logp": float(policy_logp[desirable].mean().detach()) if desirable.any() else float(policy_logp.mean().detach()),
        "rejected_logp": float(policy_logp[~desirable].mean().detach()) if (~desirable).any() else float(policy_logp.mean().detach()),
        "chosen_reward": float(reward[desirable].mean().detach()) if desirable.any() else 0.0,
        "rejected_reward": float(reward[~desirable].mean().detach()) if (~desirable).any() else 0.0,
        "margin": 0.0,
        "accuracy": 0.0,
    }
    if desirable.any() and (~desirable).any():
        stats["margin"] = stats["chosen_reward"] - stats["rejected_reward"]
    return stats


# [listing: orpo-loss]
def orpo_loss(chosen_logp, rejected_logp, chosen_len, rejected_len, lam=0.1):
    """SFT on the length-normalised chosen log-prob plus lambda times the negative log-sigmoid of the log-odds ratio."""
    c = _mean_logp(chosen_logp, chosen_len)
    r = _mean_logp(rejected_logp, rejected_len)
    log_or = _log_odds(c) - _log_odds(r)
    sft = -c.mean()
    or_term = -F.logsigmoid(log_or).mean()
    loss = sft + lam * or_term
    stats = family_stats(chosen_logp, rejected_logp, c, r, loss)
    stats["sft"] = float(sft.detach())
    stats["or_term"] = float(or_term.detach())
    stats["log_odds_ratio"] = float(log_or.mean().detach())
    return loss, stats
# [/listing]


# [listing: simpo-loss]
def simpo_loss(chosen_logp, rejected_logp, chosen_len, rejected_len, beta=2.0, gamma=1.0, normalise=True):
    """Reference-free logistic loss on length-normalised log-probs, minus a target margin gamma."""
    if normalise:
        c = _mean_logp(chosen_logp, chosen_len)
        r = _mean_logp(rejected_logp, rejected_len)
    else:
        c, r = chosen_logp, rejected_logp
    margin = beta * (c - r) - gamma
    loss = -F.logsigmoid(margin).mean()
    stats = family_stats(chosen_logp, rejected_logp, beta * c, beta * r, loss)
    stats["simpo_margin"] = float(margin.mean().detach())
    stats["normalise"] = bool(normalise)
    return loss, stats
# [/listing]


# [listing: apo-zero]
def apo_zero_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta):
    """APO-zero (TRL 1.18.0, Eq. 7 of D'Oosterlinck et al.): raise the chosen log-ratio and lower the rejected one, separately."""
    chosen_ratio = chosen_logp - ref_chosen
    rejected_ratio = rejected_logp - ref_rejected
    loss = (1 - torch.sigmoid(beta * chosen_ratio) + torch.sigmoid(beta * rejected_ratio)).mean()
    chosen_r = implicit_rewards(chosen_logp, ref_chosen, beta)
    rejected_r = implicit_rewards(rejected_logp, ref_rejected, beta)
    return loss, family_stats(chosen_logp, rejected_logp, chosen_r, rejected_r, loss)
# [/listing]


def apo_down_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta):
    """APO-down (TRL 1.18.0, Eq. 8): lower both log-ratios, and lower the rejected side more."""
    chosen_ratio = chosen_logp - ref_chosen
    rejected_ratio = rejected_logp - ref_rejected
    loss = (torch.sigmoid(beta * chosen_ratio) + (1 - torch.sigmoid(beta * (chosen_ratio - rejected_ratio)))).mean()
    chosen_r = implicit_rewards(chosen_logp, ref_chosen, beta)
    rejected_r = implicit_rewards(rejected_logp, ref_rejected, beta)
    return loss, family_stats(chosen_logp, rejected_logp, chosen_r, rejected_r, loss)


# [listing: rdpo-loss]
def rdpo_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta, chosen_len, rejected_len, alpha):
    """Length-regularised DPO (Park et al.): tax the implicit-reward margin by alpha times the length gap."""
    margin = beta * ((chosen_logp - ref_chosen) - (rejected_logp - ref_rejected))
    margin = margin - alpha * (chosen_len.to(dtype=margin.dtype) - rejected_len.to(dtype=margin.dtype))
    loss = -F.logsigmoid(margin).mean()
    chosen_r = implicit_rewards(chosen_logp, ref_chosen, beta)
    rejected_r = implicit_rewards(rejected_logp, ref_rejected, beta)
    stats = family_stats(chosen_logp, rejected_logp, chosen_r, rejected_r, loss)
    stats["taxed_margin"] = float(margin.mean().detach())
    stats["alpha"] = float(alpha)
    return loss, stats
# [/listing]


def ln_dpo_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, beta, chosen_len, rejected_len):
    """DPO on mean token log-probabilities rather than sequence sums."""
    from .dpo_from_scratch import dpo_loss
    return dpo_loss(_mean_logp(chosen_logp, chosen_len), _mean_logp(rejected_logp, rejected_len),
                    _mean_logp(ref_chosen, chosen_len), _mean_logp(ref_rejected, rejected_len), beta)


# TRL 1.18.0 comparison arms, used only in the Chapter 29 unit checks.
def trl_ipo_loss(chosen_logratios, rejected_logratios, chosen_len, rejected_len, beta):
    """TRL 1.18.0 IPO arm: (mean-token log-ratio margin - 1/(2 beta))^2."""
    ipo_delta = _mean_logp(chosen_logratios, chosen_len) - _mean_logp(rejected_logratios, rejected_len)
    return (ipo_delta - 1.0 / (2.0 * beta)) ** 2


def trl_apo_zero_loss(chosen_logratios, rejected_logratios, beta):
    """TRL 1.18.0 apo_zero arm."""
    return (1 - torch.sigmoid(beta * chosen_logratios)) + torch.sigmoid(beta * rejected_logratios)


def trl_kto_terms(chosen_logratios, rejected_logratios, kl, beta):
    """TRL 1.18.0 kto arm, returned as the two per-side loss tensors."""
    chosen = 1 - F.sigmoid(beta * (chosen_logratios - kl))
    rejected = 1 - F.sigmoid(beta * (kl - rejected_logratios))
    return chosen, rejected
