"""PPO for language models: clipped surrogate, value loss, KL-shaped rewards.

Built on the policy-gradient primitives in `pg_core`. The four roles in a
typical RLHF step are the actor, a value head (the critic), a frozen
reference policy, and a reward model. Chapter 27 wires them to Juno Tone.
"""
import torch
import torch.nn.functional as F

from .pg_core import completion_logprob, gae, kl_div, token_logprobs, values_along


# [listing: ratio]
def clipped_surrogate(new_lp, old_lp, adv, keep, clip_eps=0.2):
    """PPO clip objective, as a loss: minus the min of unclipped and clipped terms."""
    ratio = (new_lp - old_lp.detach()).exp()
    adv = adv.detach() if adv.dim() > 1 else adv.detach().unsqueeze(1)
    unclipped = ratio * adv
    if clip_eps is None:
        obj, clip_frac = unclipped, ratio.new_zeros(())
    else:
        obj = torch.min(unclipped, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
        clip_frac = (((ratio - 1).abs() > clip_eps).float() * keep).sum() / keep.sum().clamp(min=1)
    return -(obj * keep).sum() / keep.sum().clamp(min=1), ratio, clip_frac
# [/listing]


# [listing: value-loss]
def value_loss(values, returns, keep, old_values=None, clip_eps=None):
    """Squared error on kept tokens, optionally clipped around the sampling-time values."""
    unclipped = (values - returns.detach()).pow(2)
    if clip_eps is None or old_values is None:
        loss_t = unclipped
    else:
        clipped_v = old_values.detach() + (values - old_values.detach()).clamp(-clip_eps, clip_eps)
        loss_t = torch.max(unclipped, (clipped_v - returns.detach()).pow(2))
    return (loss_t * keep).sum() / keep.sum().clamp(min=1)
# [/listing]


# [listing: shape-reward]
def shape_rewards(rewards, tok_lp, ref_lp, keep, beta=0.0):
    """Terminal reward minus a per-sequence KL penalty to the reference policy."""
    kl = ((tok_lp - ref_lp) * keep).sum(1)
    return rewards - beta * kl, kl
# [/listing]


# [listing: place-terminal]
def place_terminal(rewards, keep):
    """Put a sequence reward on the last kept token; earlier tokens get zero."""
    term = torch.zeros(keep.shape, dtype=rewards.dtype, device=rewards.device)
    last = keep.long().sum(1).clamp(min=1) - 1
    term[torch.arange(term.size(0), device=term.device), last] = rewards
    return term
# [/listing]


# [listing: adv-norm]
def normalise_kept(adv, keep):
    """Centre and scale advantages over kept tokens only."""
    flat = adv[keep.bool()]
    return (adv - flat.mean()) / (flat.std() + 1e-4)
# [/listing]


# [listing: ppo-losses]
def ppo_losses(new_lp, old_lp, adv, keep, values, returns, vf_coef=0.5,
               clip_eps=0.2, old_values=None, value_clip=None):
    """Policy, value and total losses for one minibatch, plus the clip fraction."""
    pol, ratio, clip_frac = clipped_surrogate(new_lp, old_lp, adv, keep, clip_eps)
    vf = value_loss(values, returns, keep, old_values, value_clip)
    return pol + vf_coef * vf, pol, vf, ratio, clip_frac
# [/listing]


# [listing: memory]
def memory_bytes(n_actor, n_critic, n_ref, n_reward, bytes_per=4):
    """Weight memory for the four RLHF roles, in bytes."""
    roles = dict(actor=n_actor, critic=n_critic, reference=n_ref, reward=n_reward)
    roles["total"] = sum(roles.values())
    return {k: int(v * bytes_per) for k, v in roles.items()}
# [/listing]


@torch.no_grad()
def cached_rollout(model, prompt_ids, max_new, temperature=1.0, eos=10, stop=True):
    """Sample completions, reusing a KV cache when the model is a Wren."""
    if not hasattr(model, "blocks"):
        from .pg_core import rollout
        return rollout(model, prompt_ids, max_new, temperature, eos, stop)
    B, P = prompt_ids.shape
    caches = [dict() for _ in model.blocks]
    logits = model(prompt_ids, caches)
    pieces, active = [], torch.ones(B, dtype=torch.bool, device=prompt_ids.device)
    for t in range(max_new):
        lg = logits[:, -1] / max(temperature, 1e-6)
        nxt = lg.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial(lg.softmax(-1), 1)
        if stop:
            nxt = torch.where(active.unsqueeze(1), nxt, torch.full_like(nxt, eos))
            active = active & (nxt.squeeze(1) != eos)
        pieces.append(nxt)
        if stop and not bool(active.any()):
            pieces.extend([torch.full_like(nxt, eos) for _ in range(max_new - t - 1)])
            break
        logits = model(nxt, caches, start=P + t)
    return prompt_ids, torch.cat(pieces, 1)


def entropy_kept(model, prompt_ids, new_ids, keep):
    """Mean token entropy of the actor over kept completion tokens."""
    full = torch.cat([prompt_ids, new_ids], 1)
    dist = model(full[:, :-1])[:, prompt_ids.size(1) - 1:].softmax(-1)
    ent = -(dist * dist.clamp(min=1e-12).log()).sum(-1)
    return (ent * keep).sum() / keep.sum().clamp(min=1)
