"""Shared helpers for the Chapter 25 lab.

The policy is the Chapter 14 clerk-SFT Wren (771,200 parameters). The task is
the same fluid-total checker, so the starting accuracy is a measured number
rather than a fresh hope. Rewards in this chapter are shifted (10 if exact,
1 otherwise) so a missing baseline has something to be wrong about.
"""
import json, random, sys
import torch
from kiln import ROOT
from kiln.wren import Wren, WrenConfig, encode, decode, evaluate as notes_loss
from kiln.corpus import train_val_ids
from kiln.speedrun import task
from kiln.rl import (
    ValueHead, advantages, completion_logprob, gae, hidden_and_logits,
    kl_div, pg_loss, rollout, token_logprobs, values_along,
)
from kiln.rl.pg_core import flat_grads
sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

RES = ROOT / "ch25" / "results.json"
CK = ROOT / "checkpoints"
START_CKPT = "wren_ch14_sft_noisy"
EOS, MAX_NEW = task.NL, 6
PROMPT_N, GROUP = 8, 8
FLUID_TR, FLUID_TE = task.split()


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


# [listing: cached]
def cached(key, fn, ckpt=None):
    """Run fn(log) once; store its log and return value. Reprint on later runs."""
    r = results()
    if key in r and (ckpt is None or (CK / f"{ckpt}.pt").exists()):
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []
    def log(s):
        print(s); lines.append(s)
    v = fn(log)
    r = results(); r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v
# [/listing]


def load(name=START_CKPT):
    ck = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    return m


def save(model, name):
    CK.mkdir(exist_ok=True)
    torch.save({"cfg": model.c.__dict__, "state": model.state_dict()}, CK / f"{name}.pt")


def pad_prompts(texts):
    """Right-pad prompt ids. Fluid prompts are already one length; the pad is for safety."""
    ids = [encode(t) for t in texts]
    w = max(len(x) for x in ids)
    out = torch.zeros(len(ids), w, dtype=torch.long)
    for i, x in enumerate(ids):
        out[i, :len(x)] = torch.tensor(x)
    return out


def new_text(new_ids):
    return [decode(row.tolist()) for row in new_ids]


# [listing: reward]
def reward_text(a, b, completion, kind="shifted"):
    """Grade a fluid-total completion. `kind` is binary, shifted, or loose."""
    exact = task.reward(a, b, completion)          # 1.0 if the first line is the right total
    if kind == "binary":
        return exact
    if kind == "shifted":
        return 10.0 if exact else 1.0
    if kind == "loose":
        gold = f"{a + b}ml"
        return 10.0 if gold in completion else 1.0
    raise ValueError(kind)
# [/listing]


def expand(pairs, group=GROUP):
    return [p for p in pairs for _ in range(group)]


def score_rollout(pairs, new_ids, kind="shifted"):
    comps = new_text(new_ids)
    r = torch.tensor([reward_text(a, b, c, kind) for (a, b), c in zip(pairs, comps)], dtype=torch.float32)
    return r, comps


def exact_rate(r, kind="shifted"):
    return (r == (10.0 if kind in ("shifted", "loose") else 1.0)).float().mean().item()


def _terminal(r, keep):
    term = torch.zeros_like(keep, dtype=torch.float32)
    last = keep.long().sum(1).clamp(min=1) - 1
    term[torch.arange(term.size(0)), last] = r
    return term


def mc_returns(r, keep):
    """Monte Carlo return (gamma=1): the terminal reward on every kept token of the row."""
    ret = torch.zeros_like(keep, dtype=torch.float32)
    last = keep.long().sum(1).clamp(min=1) - 1
    ret[torch.arange(ret.size(0)), last] = r
    for t in range(ret.size(1) - 2, -1, -1):
        ret[:, t] = torch.where((keep[:, t] > 0) & (ret[:, t] == 0), ret[:, t + 1], ret[:, t])
    return ret


def bundle(model, pairs, kind="shifted", temperature=1.0, group=GROUP, critic=None, stop=True, max_new=None):
    """One rollout batch and the tensors every advantage estimator needs, computed once."""
    reps = expand(pairs, group)
    x = pad_prompts([task.prompt(a, b) for a, b in reps])
    _, new = rollout(model, x, max_new or MAX_NEW, temperature=temperature, eos=EOS, stop=stop)
    r, comps = score_rollout(reps, new, kind)
    tok_lp = token_logprobs(model, x, new)
    _, keep, ntok = completion_logprob(new, tok_lp, eos=EOS)
    if not stop:
        keep = torch.ones_like(keep)
        ntok = keep.sum(1)
    out = dict(x=x, new=new, r=r, tok_lp=tok_lp, keep=keep, ntok=ntok, comps=comps, pairs=reps)
    if critic is not None:
        out["v"] = values_along(model, critic, x, new)
        hid, _ = hidden_and_logits(model, x)
        out["v0"] = critic(hid[:, -1])
    return out


def loss_for(kind, bun, group=GROUP, lam=0.95, detach_adv=True, flip_sign=False):
    r, tok_lp, keep = bun["r"], bun["tok_lp"], bun["keep"]
    if kind == "gae":
        v = bun["v"].detach() if detach_adv else bun["v"]
        adv = gae(_terminal(r, keep), v, gamma=1.0, lam=lam, keep=keep)
    else:
        values = bun.get("v0")
        if values is not None and detach_adv:
            values = values.detach()
        adv = advantages(r, group=group, kind=kind, values=values)
    if flip_sign:
        adv = -adv
    if detach_adv:
        return pg_loss(tok_lp, adv, keep)
    if adv.dim() == 1:
        adv = adv.unsqueeze(1)
    return -(adv * tok_lp * keep).sum() / keep.sum().clamp(min=1)


def rl_step(model, opt, pairs, kind="group", reward_kind="shifted",
            ref=None, beta=0.0, critic=None, critic_opt=None, lam=0.95,
            flip_sign=False, detach_adv=True, temperature=1.0, clip=1.0, group=GROUP,
            stop=True, max_new=None):
    """Roll out, score, compute advantages, add optional KL and critic losses, and step."""
    bun = bundle(model, pairs, reward_kind, temperature, group, critic, stop=stop, max_new=max_new)
    loss = loss_for(kind, bun, group, lam, detach_adv, flip_sign)
    stats = {"kl": 0.0, "length": bun["keep"].sum(1).float().mean().item()}
    if ref is not None and beta:
        k = kl_div(bun["tok_lp"], token_logprobs(ref, bun["x"], bun["new"]), bun["keep"])
        loss = loss + beta * k
        stats["kl"] = k.item()
    if critic is not None and critic_opt is not None:
        v = bun["v"] if "v" in bun else values_along(model, critic, bun["x"], bun["new"])
        ret = mc_returns(bun["r"], bun["keep"])
        loss = loss + 0.5 * (((v[:, :-1] - ret) ** 2) * bun["keep"]).sum() / bun["keep"].sum().clamp(min=1)
        stats["value"] = v[:, 0].mean().item()
    opt.zero_grad()
    if critic_opt is not None:
        critic_opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
    opt.step()
    if critic_opt is not None:
        torch.nn.utils.clip_grad_norm_(critic.parameters(), clip)
        critic_opt.step()
    stats.update(reward=bun["r"].mean().item(), grad_norm=gn, exact=exact_rate(bun["r"], reward_kind))
    return stats, bun


@torch.no_grad()
def accuracy(model, pairs, temperature=0.0, bs=100):
    """Exact-match rate, overall and split by carry, matching Chapter 14's scorer."""
    from kiln.speedrun import rl_loop as R
    return R.accuracy(model, pairs, temperature=temperature, bs=bs)


@torch.no_grad()
def mean_kl(model, ref, pairs, group=4, temperature=1.0, n=16):
    pick = pairs[:n]
    bun = bundle(model, pick, "shifted", temperature, group, critic=None)
    return kl_div(token_logprobs(model, bun["x"], bun["new"]),
                  token_logprobs(ref, bun["x"], bun["new"]), bun["keep"]).item()


@torch.no_grad()
def policy_entropy(model, pairs, group=4, temperature=1.0, n=16):
    bun = bundle(model, pairs[:n], "shifted", temperature, group, critic=None)
    full = torch.cat([bun["x"], bun["new"]], 1)
    dist = model(full[:, :-1])[:, bun["x"].size(1) - 1:].softmax(-1)
    ent = -(dist * dist.clamp(min=1e-12).log()).sum(-1)
    return (ent * bun["keep"]).sum().item() / bun["keep"].sum().clamp(min=1).item()


@torch.no_grad()
def notes_val(model, n=8, seed=123):
    """Held-out Juniper notes loss in nats/byte, the Chapter 14 forgetting probe."""
    _, va = train_val_ids()
    return notes_loss(model, va, n=n, seed=seed)


def sample_pairs(rng, pool, n=PROMPT_N):
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def ramble_len(comps):
    """Mean number of characters after the first newline, a loose-reward loophole."""
    extra = []
    for c in comps:
        parts = c.split("\n", 1)
        extra.append(len(parts[1]) if len(parts) > 1 else 0)
    return sum(extra) / max(len(extra), 1)


def load_critic(name="wren_ch25_critic"):
    ck = torch.load(CK / f"{name}.pt", map_location="cpu", weights_only=False)
    critic = ValueHead(ck["cfg"]["d"]); critic.load_state_dict(ck["state"])
    return critic
