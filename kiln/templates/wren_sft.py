"""Supervised fine-tuning for Wren with labels, padding and packing.

Wren's own forward pass (kiln/wren.py) has one causal mask for the whole row. Packing needs a
block-diagonal mask and positions that restart for each document, so this module runs Wren's
weights through its own attention. The weights and the arithmetic are otherwise identical."""
import math, random, time
import torch, torch.nn.functional as F
from kiln.wren import Wren, WrenConfig

TURN, EOS = 256, 257          # Wren's two special tokens: start of a turn, end of a reply
IGNORE = -100
REPLY = {"emergency": "EMERGENCY. Please call the emergency line now.",
         "urgent": "URGENT. We will book you in today.",
         "routine": "ROUTINE. Book a normal appointment online."}

# [listing: wren-template]
def render_ids(note, reply=None):
    """Wren's chat template: TURN 'user: ' note TURN 'vet: ' reply EOS. Returns (ids, reply_start)."""
    ids = [TURN] + list(f"user: {note}".encode()) + [TURN] + list(b"vet: ")
    start = len(ids)
    if reply is not None: ids += list(reply.encode()) + [EOS]
    return ids, start
# [/listing]

def make(rows):
    out = []
    for r in rows:
        ids, s = render_ids(r["text"], REPLY[r["label"]]); out.append((ids, s, r["label"]))
    return out

def rope_b(x, pos):
    """kiln.wren.rope, with a separate position vector for every row: x (B, H, T, d), pos (B, T)."""
    d = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
    ang = (pos[..., None].float() * inv)[:, None]                  # (B, 1, T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

# [listing: masked-forward]
def forward(model, idx, pos, doc, x=None):
    """Wren forward with per-token positions and a mask that is causal *and* within-document.
    idx, pos, doc: (B, T) tensors. Tokens with doc == -1 are padding and attend to nothing new."""
    c = model.c; B, T = idx.shape
    same = doc[:, :, None] == doc[:, None, :]
    mask = (same & torch.ones(T, T, dtype=torch.bool).tril())[:, None]        # (B, 1, T, T)
    x = model.emb(idx) if x is None else x                                   # x: embeddings, for gradient probes
    for b in model.blocks:
        a, h = b.att, b.n1(x); hd = a.hd
        q = a.q(h).view(B, T, c.n_head, hd).transpose(1, 2)
        k, v = a.kv(h).view(B, T, 2, c.n_kv_head, hd).permute(2, 0, 3, 1, 4)
        q, k = rope_b(q, pos), rope_b(k, pos)
        rep = c.n_head // c.n_kv_head; k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + a.o((att @ v).transpose(1, 2).reshape(B, T, c.d))
        g = b.n2(x); x = x + b.down(F.silu(b.gate(g)) * b.up(g))
    return model.norm(x) @ model.emb.weight.T
# [/listing]

# [listing: batches]
def padded_batch(items, ctx, response_only=True, pad_id=EOS, mask_by_id=False):
    """One conversation per row, padded to ctx. Labels are next tokens; prompt tokens are ignored
    when response_only. mask_by_id=True reproduces the common bug: ignore every token equal to pad_id."""
    X, Y, P, D = [], [], [], []
    for ids, s, _ in items:
        ids = ids[:ctx + 1]; n = len(ids) - 1
        x, y = ids[:-1], ids[1:]
        lab = [t if (not response_only or j + 1 >= s) else IGNORE for j, t in enumerate(y)]
        if mask_by_id: lab = [IGNORE if t == pad_id else t for t in lab]
        X.append(x + [pad_id] * (ctx - n)); Y.append(lab + [IGNORE] * (ctx - n))
        P.append(list(range(n)) + [0] * (ctx - n)); D.append([0] * n + [-1] * (ctx - n))
    return [torch.tensor(a) for a in (X, Y, P, D)]

def packed_batch(rows_of_items, ctx, doc_mask=True, response_only=True):
    """Several conversations per row. Without doc_mask, every token can attend to earlier
    conversations in the row and positions run on across them (naive concatenation)."""
    X, Y, P, D = [], [], [], []
    for items in rows_of_items:
        x, y, p, d = [], [], [], []
        for k, (ids, s, _) in enumerate(items):
            xi, yi = ids[:-1], ids[1:]
            x += xi; y += [t if (not response_only or j + 1 >= s) else IGNORE for j, t in enumerate(yi)]
            p += list(range(len(xi))); d += [k] * len(xi)
        n = len(x)
        if not doc_mask: p, d = list(range(n)), [0] * n
        X.append(x + [EOS] * (ctx - n)); Y.append(y + [IGNORE] * (ctx - n))
        P.append(p + [0] * (ctx - n)); D.append(d + [-1] * (ctx - n))
    return [torch.tensor(a) for a in (X, Y, P, D)]
# [/listing]

def train(model, make_batch, steps, lr=3e-3, seed=0):
    torch.manual_seed(seed); opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, steps // 20); t0 = time.time(); seen = 0
    for s in range(1, steps + 1):
        f = s / warm if s <= warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))
        for gr in opt.param_groups: gr["lr"] = lr * f
        X, Y, P, D = make_batch(s)
        loss = F.cross_entropy(forward(model, X, P, D).flatten(0, 1), Y.flatten(), ignore_index=IGNORE)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        seen += int((D >= 0).sum())
    return {"loss": loss.item(), "seconds": time.time() - t0, "real_tokens": seen}

def _layer_kv(b, c, h, pos):
    a = b.att; B, T, _ = h.shape
    q = a.q(h).view(B, T, c.n_head, a.hd).transpose(1, 2)
    k, v = a.kv(h).view(B, T, 2, c.n_kv_head, a.hd).permute(2, 0, 3, 1, 4)
    return rope_b(q, pos), rope_b(k, pos), v

def _attend(b, c, x, q, k, v, mask):
    rep = c.n_head // c.n_kv_head; k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    att = ((q @ k.transpose(-1, -2)) / math.sqrt(b.att.hd)).masked_fill(~mask, float("-inf")).softmax(-1)
    B, _, T, _ = q.shape
    x = x + b.att.o((att @ v).transpose(1, 2).reshape(B, T, c.d))
    g = b.n2(x); return x + b.down(F.silu(b.gate(g)) * b.up(g))

# [listing: generate-eval]
@torch.no_grad()
def generate(model, prompts, max_new=70):
    """Greedy decoding for a batch of prompts, left-padded, with a KV cache. Returns the new tokens
    for each prompt (EOS excluded) and whether it ended with EOS."""
    c, B, T = model.c, len(prompts), max(map(len, prompts))
    X = torch.tensor([[EOS] * (T - len(p)) + list(p) for p in prompts])
    valid = torch.tensor([[False] * (T - len(p)) + [True] * len(p) for p in prompts])
    pos = (valid.cumsum(1) - 1).clamp(min=0)
    mask = (valid[:, None, :] & torch.ones(T, T, dtype=torch.bool).tril()) | torch.eye(T, dtype=torch.bool)
    x, cache = model.emb(X), []
    for b in model.blocks:
        q, k, v = _layer_kv(b, c, b.n1(x), pos); cache.append([k, v]); x = _attend(b, c, x, q, k, v, mask[:, None])
    nxt = (model.norm(x[:, -1:]) @ model.emb.weight.T).argmax(-1)          # (B, 1)
    out, done, stopped = [[] for _ in prompts], torch.zeros(B, dtype=torch.bool), torch.zeros(B, dtype=torch.bool)
    p = pos[:, -1:]
    for _ in range(max_new):
        is_eos = nxt[:, 0] == EOS
        stopped |= is_eos & ~done; done |= is_eos
        for i in (~done).nonzero().flatten().tolist(): out[i].append(int(nxt[i, 0]))
        if bool(done.all()): break
        p = p + 1; valid = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool)], 1)
        x = model.emb(nxt)
        for li, b in enumerate(model.blocks):
            q, k, v = _layer_kv(b, c, b.n1(x), p)
            cache[li][0] = torch.cat([cache[li][0], k], 2); cache[li][1] = torch.cat([cache[li][1], v], 2)
            x = _attend(b, c, x, q, cache[li][0], cache[li][1], valid[:, None, None, :])
        nxt = (model.norm(x) @ model.emb.weight.T).argmax(-1)
    return out, stopped.tolist()

def reply_eval(model, items, max_new=70):
    """Label accuracy, share of replies that ended with EOS, and mean reply length in tokens."""
    outs, stopped = generate(model, [ids[:s] for ids, s, _ in items], max_new)
    ok = sum(bytes(t for t in o if t < 256).decode("utf-8", "replace").startswith(lab.upper())
             for o, (_, _, lab) in zip(outs, items))
    n = len(items); return ok / n, sum(stopped) / n, sum(map(len, outs)) / n
# [/listing]

def new_model(ctx=256, seed=0):
    torch.manual_seed(seed); return Wren(WrenConfig(vocab=258, ctx=ctx))
