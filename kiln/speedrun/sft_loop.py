"""A minimal SFT loop in pure PyTorch: tokenise, mask the prompt, cross-entropy on the answer, AdamW."""
import math, random, time
import torch, torch.nn.functional as F
from kiln.wren import encode

IGNORE = -100

# [listing: example]
def example(p, c):
    """Token ids for prompt+completion, and labels that ignore the prompt."""
    ids = encode(p + c)
    labels = [IGNORE] * len(encode(p)) + encode(c)
    return ids, labels
# [/listing]

# [listing: collate]
def collate(rows, pad=0):
    """Right-pad to the longest row; inputs drop the last token, labels drop the first."""
    L = max(len(i) for i, _ in rows)
    x = torch.tensor([i + [pad] * (L - len(i)) for i, _ in rows])
    y = torch.tensor([l + [IGNORE] * (L - len(l)) for _, l in rows])
    return x[:, :-1], y[:, 1:]
# [/listing]

# [listing: sft-step]
def sft_step(model, opt, x, y):
    logits = model(x)                                    # (batch, time, vocab)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()
# [/listing]

# [listing: sft-loop]
def sft(model, pairs, steps=600, bs=64, lr=1e-3, seed=0, log_every=100, log=print):
    rows = [example(p, c) for p, c in pairs]
    rng = random.Random(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = lr * min(1, s / 30) * 0.5 * (1 + math.cos(math.pi * s / steps))
        loss = sft_step(model, opt, *collate(rng.sample(rows, bs)))
        if s % log_every == 0: hist.append((s, loss)); log(f"sft step {s:4d}  loss {loss:.3f}  ({time.time()-t0:.0f}s)")
    return hist
# [/listing]
