"""Mixture schedules and mixed batches for continued pre-training.

A batch is drawn from one or more token streams with weights that can stay
constant or anneal over the run. Compute-equivalent replay, in the sense of
Ibrahim et al. (2024), is just a weight on the replay stream: every step still
sees the same number of tokens.
"""
import torch

# [listing: stream-weight]
def stream_weight(step, steps, start, end, schedule="linear"):
    """Domain-stream weight at a 1-based step. `constant` ignores `end`."""
    if schedule == "constant" or steps <= 1:
        return float(start)
    t = min(max(step, 1), steps) / steps
    if schedule == "cosine":
        import math
        return float(end + 0.5 * (start - end) * (1 + math.cos(math.pi * t)))
    return float(start + (end - start) * t)
# [/listing]


def _crop(data, ctx, g):
    i = int(torch.randint(len(data) - ctx - 1, (1,), generator=g).item())
    return data[i:i + ctx], data[i + 1:i + ctx + 1]


# [listing: mixed-batch]
def mixed_batch(streams, weights, ctx, bs, g):
    """Return `(x, y)` of shape `(bs, ctx)` drawn from weighted streams."""
    w = torch.tensor(weights, dtype=torch.float)
    w = w / w.sum()
    xs, ys = [], []
    for _ in range(bs):
        k = int(torch.multinomial(w, 1, generator=g).item())
        x, y = _crop(streams[k], ctx, g)
        xs.append(x); ys.append(y)
    return torch.stack(xs), torch.stack(ys)
# [/listing]
