"""Wren: a decoder-only transformer small enough to read and to train on a CPU.

Pre-norm blocks, RoPE, grouped-query attention, SwiGLU feed-forward, tied
embeddings, and a KV cache. `causal=False` exists only so Chapter 5 can show
what happens when the mask is removed.
"""
import math, time
from dataclasses import dataclass
import torch, torch.nn as nn, torch.nn.functional as F

@dataclass
class WrenConfig:
    vocab: int = 256
    ctx: int = 128
    d: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2        # grouped-query attention: 2 K/V heads shared by 4 query heads
    ffn_mult: float = 2.75
    causal: bool = True

# [listing: rope]
def rope(x, pos):
    """Rotate pairs of channels by a position-dependent angle (RoFormer)."""
    d = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos[:, None].float() * inv[None, :]                 # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
# [/listing]

# [listing: attention]
class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c, self.hd = c, c.d // c.n_head
        self.q = nn.Linear(c.d, c.d, bias=False)
        self.kv = nn.Linear(c.d, 2 * c.n_kv_head * self.hd, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)

    def forward(self, x, pos, cache=None):
        B, T, _ = x.shape; c = self.c
        q = self.q(x).view(B, T, c.n_head, self.hd).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, c.n_kv_head, self.hd).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        if cache is not None:                                   # append to the KV cache
            if "k" in cache: k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        rep = c.n_head // c.n_kv_head
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        if c.causal:
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
            att = att.masked_fill(~mask, float("-inf"))
        self.last_att = att.softmax(-1)
        y = (self.last_att @ v).transpose(1, 2).reshape(B, T, c.d)
        return self.o(y)
# [/listing]

# [listing: block]
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = int(c.ffn_mult * c.d)
        self.n1, self.n2 = nn.RMSNorm(c.d), nn.RMSNorm(c.d)
        self.att = Attention(c)
        self.up, self.gate, self.down = nn.Linear(c.d, h, bias=False), nn.Linear(c.d, h, bias=False), nn.Linear(h, c.d, bias=False)

    def forward(self, x, pos, cache=None):
        x = x + self.att(self.n1(x), pos, cache)                # residual stream: read, write back
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))
# [/listing]

class Wren(nn.Module):
    def __init__(self, c=WrenConfig()):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = nn.RMSNorm(c.d)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, caches=None, start=0, hidden=False):
        pos = torch.arange(start, start + idx.shape[1], device=idx.device)
        x, hs = self.emb(idx), []
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i]); hs.append(x)
        logits = self.norm(x) @ self.emb.weight.T               # tied input/output embeddings
        return (logits, hs) if hidden else logits

    def n_params(self): return sum(p.numel() for p in self.parameters())

# [listing: generate]
    @torch.no_grad()
    def generate(self, idx, n, cache=True, temperature=0.0):
        """Prefill once, then decode one token at a time, reusing the KV cache if asked."""
        caches = [dict() for _ in self.blocks] if cache else None
        logits = self(idx, caches)
        out = idx
        for _ in range(n):
            nxt = logits[:, -1].argmax(-1, keepdim=True) if temperature == 0 else \
                torch.multinomial((logits[:, -1] / temperature).softmax(-1), 1)
            out = torch.cat([out, nxt], 1)
            if out.shape[1] >= self.c.ctx: break
            logits = self(nxt, caches, start=out.shape[1] - 1) if cache else self(out)
        return out
# [/listing]

def encode(s): return list(s.encode("utf-8"))
def decode(ids): return bytes(i for i in ids if i < 256).decode("utf-8", "replace")

def batches(ids, ctx, bs, g):
    data = torch.tensor(ids)
    ix = torch.randint(len(data) - ctx - 1, (bs,), generator=g)
    return torch.stack([data[i:i + ctx] for i in ix]), torch.stack([data[i + 1:i + ctx + 1] for i in ix])

def train(model, ids, steps=600, bs=32, lr=3e-3, seed=0, log_every=100, val_ids=None, log=print):
    """AdamW with linear warm-up and cosine decay. Returns the list of (step, train_loss, val_loss)."""
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, steps // 20); hist = []; t0 = time.time()
    for s in range(1, steps + 1):
        f = s / warm if s <= warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
        for gr in opt.param_groups: gr["lr"] = lr * f
        x, y = batches(ids, model.c.ctx, bs, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % log_every == 0 or s == steps:
            vl = evaluate(model, val_ids) if val_ids is not None else float("nan")
            hist.append((s, loss.item(), vl))
            log(f"step {s:4d}  train {loss.item():.3f}  val {vl:.3f}  ({time.time()-t0:.0f}s)")
    return hist

@torch.no_grad()
def evaluate(model, ids, n=16, seed=123):
    g = torch.Generator().manual_seed(seed)
    x, y = batches(ids, model.c.ctx, n, g)
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
