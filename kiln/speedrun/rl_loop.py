"""Policy, reward and rollout as three small functions, and a group-baseline REINFORCE update (GRPO-style,
without clipping or a KL term) written from scratch for Wren."""
import random, time
import torch, torch.nn.functional as F
from kiln.wren import encode, decode
from kiln.speedrun import task

# [listing: policy]
@torch.no_grad()
def rollout(model, prompts, max_new=6, temperature=1.0):
    """Sample completions token by token. Returns prompt ids (all the same length) and new ids."""
    x = torch.tensor([encode(p) for p in prompts])
    out = x
    for _ in range(max_new):
        logits = model(out)[:, -1] / max(temperature, 1e-6)
        nxt = logits.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial(logits.softmax(-1), 1)
        out = torch.cat([out, nxt], 1)
    return x, out[:, x.shape[1]:]
# [/listing]

# [listing: logprobs]
def completion_logprob(model, x, new):
    """Sum of log pi(token) over completion tokens up to and including the first newline."""
    full = torch.cat([x, new], 1)
    logp = F.log_softmax(model(full[:, :-1]), -1)
    tok = logp[:, x.shape[1] - 1:].gather(-1, new.unsqueeze(-1)).squeeze(-1)   # (batch, max_new)
    done = (new == task.NL).cumsum(1)
    keep = (done == 0) | ((done == 1) & (new == task.NL))                         # stop after the newline
    return (tok * keep).sum(1), keep.sum(1)
# [/listing]

def text(new): return [decode(r.tolist()) for r in new]

# [listing: advantage]
def advantages(r, group, normalise=True, baseline=True):
    """r is (prompts*group,). Subtract each prompt's mean reward; optionally divide by its std."""
    g = r.view(-1, group)
    a = g - g.mean(1, keepdim=True) if baseline else g.clone()
    if normalise: a = a / (g.std(1, keepdim=True) + 1e-4)
    return a.flatten()
# [/listing]

# [listing: rl-step]
def rl_step(model, opt, pairs, group=8, temperature=1.0, normalise=True, baseline=True):
    prompts = [task.prompt(a, b) for a, b in pairs for _ in range(group)]
    x, new = rollout(model, prompts, temperature=temperature)
    comps = text(new)
    r = torch.tensor([task.reward(*pairs[i // group], c) for i, c in enumerate(comps)])
    adv = advantages(r, group, normalise, baseline)
    logp, n = completion_logprob(model, x, new)
    loss = -(adv * logp).sum() / n.sum()                  # REINFORCE with a per-prompt baseline
    opt.zero_grad(); loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step()
    flat = (r.view(-1, group).std(1) == 0).float().mean().item()
    return r.mean().item(), flat, gn
# [/listing]

# [listing: rl-loop]
def rl(model, pool, steps=150, prompts=16, group=8, lr=3e-4, seed=0, log_every=25, log=print, **kw):
    rng = random.Random(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        rew, flat, gn = rl_step(model, opt, rng.sample(pool, prompts), group, **kw)
        hist.append((s, rew, flat, gn))
        if s % log_every == 0:
            m = sum(h[1] for h in hist[-log_every:]) / log_every
            log(f"rl step {s:4d}  reward {m:.3f}  flat groups {flat:.2f}  grad norm {gn:.3f}  ({time.time()-t0:.0f}s)")
    return hist
# [/listing]

@torch.no_grad()
# [listing: accuracy]
def accuracy(model, pairs, temperature=0.0, bs=250, seed=0):
    """Share of pairs answered exactly, overall and split by carry."""
    torch.manual_seed(seed)
    hits = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        _, new = rollout(model, [task.prompt(a, b) for a, b in chunk], temperature=temperature)
        hits += [task.reward(a, b, c) for (a, b), c in zip(chunk, text(new))]
    c = [h for (a, b), h in zip(pairs, hits) if task.carry(a, b)]
    nc = [h for (a, b), h in zip(pairs, hits) if not task.carry(a, b)]
    return sum(hits) / len(hits), sum(c) / len(c), sum(nc) / len(nc)
# [/listing]
