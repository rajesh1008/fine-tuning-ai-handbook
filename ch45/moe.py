"""A tiny Mixture-of-Experts Wren: 4 experts, top-2 routing, optional load-balance loss."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiln.wren import Attention, WrenConfig, Wren


@dataclass
class WrenMoEConfig(WrenConfig):
    n_experts: int = 4
    n_active: int = 2


class Expert(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = int(c.ffn_mult * c.d)
        self.up = nn.Linear(c.d, h, bias=False)
        self.gate = nn.Linear(c.d, h, bias=False)
        self.down = nn.Linear(h, c.d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoE(nn.Module):
    def __init__(self, c: WrenMoEConfig):
        super().__init__()
        self.c = c
        self.router = nn.Linear(c.d, c.n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(c) for _ in range(c.n_experts))
        self.last_probs = None
        self.last_idx = None

    def forward(self, x):
        # x: (B, T, d). Route each token independently.
        logits = self.router(x)
        probs = logits.softmax(-1)
        # [listing: top2]
        val, idx = probs.topk(self.c.n_active, dim=-1)
        weight = val / val.sum(-1, keepdim=True).clamp_min(1e-8)
        self.last_probs, self.last_idx = probs, idx
        out = torch.zeros_like(x)
        for slot in range(self.c.n_active):
            eidx = idx[..., slot]
            w = weight[..., slot].unsqueeze(-1)
            for e in range(self.c.n_experts):
                mask = eidx == e
                if not mask.any():
                    continue
                out = out + torch.where(mask.unsqueeze(-1), w * self.experts[e](x), 0)
        return out
        # [/listing]


def aux_loss(moe: MoE, coef=0.01):
    """Switch-Transformer load-balance term: n * sum_i f_i P_i."""
    # [listing: aux-loss]
    probs, idx = moe.last_probs, moe.last_idx
    if probs is None:
        return probs.new_zeros(())
    n = probs.shape[-1]
    f = torch.zeros(n, device=probs.device)
    for e in range(n):
        f[e] = (idx == e).float().mean()
    p = probs.reshape(-1, n).mean(0)
    return coef * n * (f * p).sum()
    # [/listing]


class MoEBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.att = Attention(c)
        self.ffn = MoE(c)

    def forward(self, x, pos, cache=None):
        x = x + self.att(self.n1(x), pos, cache)
        return x + self.ffn(self.n2(x))


class WrenMoE(nn.Module):
    def __init__(self, c=None):
        super().__init__()
        self.c = c or WrenMoEConfig()
        self.emb = nn.Embedding(self.c.vocab, self.c.d)
        self.blocks = nn.ModuleList(MoEBlock(self.c) for _ in range(self.c.n_layer))
        self.norm = nn.RMSNorm(self.c.d)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, caches=None, start=0, hidden=False):
        pos = torch.arange(start, start + idx.shape[1], device=idx.device)
        x, hs = self.emb(idx), []
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i])
            hs.append(x)
        logits = self.norm(x) @ self.emb.weight.T
        return (logits, hs) if hidden else logits

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def aux(self, coef=0.01):
        terms = [aux_loss(b.ffn, coef) for b in self.blocks]
        return sum(terms) / len(terms)

    @torch.no_grad()
    def generate(self, idx, n, cache=True, temperature=0.0):
        caches = [dict() for _ in self.blocks] if cache else None
        logits = self(idx, caches)
        out = idx
        for _ in range(n):
            nxt = logits[:, -1].argmax(-1, keepdim=True) if temperature == 0 else \
                torch.multinomial((logits[:, -1] / temperature).softmax(-1), 1)
            out = torch.cat([out, nxt], 1)
            if out.shape[1] >= self.c.ctx:
                break
            logits = self(nxt, caches, start=out.shape[1] - 1) if cache else self(out)
        return out


def upcycle(dense: Wren, n_experts=4, n_active=2) -> WrenMoE:
    """Copy a dense Wren into an MoE by cloning the FFN into every expert."""
    cfg = WrenMoEConfig(**{k: getattr(dense.c, k) for k in
                           ("vocab", "ctx", "d", "n_layer", "n_head", "n_kv_head",
                            "ffn_mult", "causal")},
                        n_experts=n_experts, n_active=n_active)
    moe = WrenMoE(cfg)
    dsd = dense.state_dict()
    msd = moe.state_dict()
    for k, v in dsd.items():
        if k in msd and msd[k].shape == v.shape:
            msd[k] = v.clone()
    for i in range(cfg.n_layer):
        for j in range(n_experts):
            for name in ("up", "gate", "down"):
                src = f"blocks.{i}.{name}.weight"
                dst = f"blocks.{i}.ffn.experts.{j}.{name}.weight"
                if src in dsd:
                    msd[dst] = dsd[src].clone()
    moe.load_state_dict(msd)
    return moe


@torch.no_grad()
def routing_stats(model: WrenMoE, ids, ctx=128, n=16, seed=45):
    """Fraction of tokens assigned to each expert, plus entropy and collapse flags."""
    g = torch.Generator().manual_seed(seed)
    data = ids if torch.is_tensor(ids) else torch.tensor(ids)
    if len(data) < ctx + 2:
        data = data.repeat(math.ceil((ctx + 2) / len(data)))
    ix = torch.randint(0, len(data) - ctx, (n,), generator=g)
    x = torch.stack([data[i:i + ctx] for i in ix])
    model.eval()
    model(x)
    n_exp = model.c.n_experts
    loads = torch.zeros(n_exp)
    probs_mean = torch.zeros(n_exp)
    layers = 0
    for b in model.blocks:
        idx, probs = b.ffn.last_idx, b.ffn.last_probs
        if idx is None:
            continue
        layers += 1
        for e in range(n_exp):
            loads[e] += (idx == e).float().mean().item()
        probs_mean += probs.reshape(-1, n_exp).mean(0).detach().cpu()
    loads = (loads / max(layers, 1)).tolist()
    p = (probs_mean / max(layers, 1)).clamp_min(1e-8)
    p = p / p.sum()
    entropy = float(-(p * p.log()).sum() / math.log(n_exp))
    mx, mn = max(loads), min(loads)
    return {
        "loads": [round(v, 4) for v in loads],
        "max_load": round(mx, 4),
        "min_load": round(mn, 4),
        "entropy": round(entropy, 4),
        "collapsed": mx >= 0.85,
        "dead": sum(1 for v in loads if v < 0.02),
    }
