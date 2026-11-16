"""Policy-gradient primitives for language models: rollout, advantages, GAE, KL.

The functions are model-agnostic as long as `model(idx)` returns logits of shape
(batch, time, vocab) and `model(idx, hidden=True)` also returns per-layer hidden
states, which is Wren's interface. Chapter 25 builds the lab on top of these.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# [listing: rollout]
@torch.no_grad()
def rollout(model, prompt_ids, max_new, temperature=1.0, eos=10, stop=True):
    """Sample `max_new` tokens. If `stop`, a row that emitted `eos` is padded with `eos` after that."""
    out = prompt_ids
    active = torch.ones(prompt_ids.size(0), dtype=torch.bool, device=prompt_ids.device)
    for _ in range(max_new):
        logits = model(out)[:, -1] / max(temperature, 1e-6)
        nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial(logits.softmax(-1), 1)
        if stop:
            nxt = torch.where(active.unsqueeze(1), nxt, torch.full_like(nxt, eos))
            active = active & (nxt.squeeze(1) != eos)
        out = torch.cat([out, nxt], 1)
    return prompt_ids, out[:, prompt_ids.size(1):]
# [/listing]


# [listing: token-logprobs]
def token_logprobs(model, prompt_ids, new_ids):
    """Per-token log pi(a_t | s_t) over completion tokens, teacher-forced."""
    full = torch.cat([prompt_ids, new_ids], 1)
    logp = F.log_softmax(model(full[:, :-1]), -1)
    start = prompt_ids.size(1) - 1
    return logp[:, start:].gather(-1, new_ids.unsqueeze(-1)).squeeze(-1)
# [/listing]


# [listing: completion-logprob]
def completion_logprob(new_ids, tok_lp, eos=10):
    """Sum of token log-probs up to and including the first eos; also the keep mask and length."""
    done = (new_ids == eos).cumsum(1)
    keep = (done == 0) | ((done == 1) & (new_ids == eos))
    return (tok_lp * keep).sum(1), keep, keep.sum(1).clamp(min=1)
# [/listing]


def hidden_and_logits(model, idx):
    """Final-block hidden states after RMSNorm, plus logits, for a value head."""
    logits, hs = model(idx, hidden=True)
    return model.norm(hs[-1]), logits


# [listing: values-along]
def values_along(model, head, prompt_ids, new_ids):
    """V(s_t) at every prefix that precedes a completion token, plus a bootstrap after the last one."""
    full = torch.cat([prompt_ids, new_ids], 1)
    hid, _ = hidden_and_logits(model, full)
    p = prompt_ids.size(1)
    # hid[:, p-1 + k] is the state after seeing the prefix that precedes completion token k
    v_steps = head(hid[:, p - 1:p - 1 + new_ids.size(1)])
    v_boot = head(hid[:, p - 1 + new_ids.size(1)])
    return torch.cat([v_steps, v_boot.unsqueeze(1)], 1)
# [/listing]


# [listing: advantages]
def advantages(rewards, group=None, kind="group", normalise=False, values=None):
    """One advantage per completion. `kind` is none, mean, group, or value (R minus V)."""
    r = rewards.float()
    if kind == "none": a = r.clone()
    elif kind == "mean": a = r - r.mean()
    elif kind == "group":
        g = r.view(-1, group)
        a = (g - g.mean(1, keepdim=True)).reshape_as(r)
    elif kind == "value": a = r - values.detach()
    else: raise ValueError(kind)
    return a / (a.std() + 1e-4) if normalise else a
# [/listing]


# [listing: gae]
def gae(rewards, values, gamma=1.0, lam=0.95, keep=None):
    """Generalised advantage estimation along a padded completion. `values` has one extra bootstrap column."""
    B, T = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    mask = keep.float() if keep is not None else torch.ones_like(rewards)
    for t in range(T - 1, -1, -1):
        nxt = values[:, t + 1] * mask[:, t]
        delta = rewards[:, t] + gamma * nxt - values[:, t]
        last = delta + gamma * lam * mask[:, t] * last
        adv[:, t] = last
    return adv
# [/listing]


# [listing: pg-loss]
def pg_loss(tok_lp, adv, keep, normalise="tokens"):
    """REINFORCE: minus advantage times log-probability, over kept completion tokens."""
    # adv is (B,) for a terminal reward, or (B, T) for a token-level estimator such as GAE
    if adv.dim() == 1:
        adv = adv.detach().unsqueeze(1)
    else:
        adv = adv.detach()
    num = -(adv * tok_lp * keep).sum()
    den = keep.sum().clamp(min=1) if normalise == "tokens" else max(keep.size(0), 1)
    return num / den
# [/listing]


# [listing: kl]
def kl_div(tok_lp, ref_lp, keep):
    """Mean per-token KL(pi || pi_ref) on kept tokens, equal to E[log pi - log pi_ref]."""
    return ((tok_lp - ref_lp) * keep).sum() / keep.sum().clamp(min=1)
# [/listing]


# [listing: value-head]
class ValueHead(nn.Module):
    """A two-layer critic that maps a hidden state to a scalar V(s)."""
    def __init__(self, d, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h):
        return self.net(h).squeeze(-1)
# [/listing]


def flat_grads(model):
    """Concatenate parameter gradients into one vector; missing grads become zeros."""
    parts = []
    for p in model.parameters():
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), device=p.device))
        else:
            parts.append(p.grad.detach().flatten())
    return torch.cat(parts)
