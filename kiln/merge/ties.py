"""TIES: trim, elect a sign, then merge only agreeing values (Yadav et al., 2023)."""
from __future__ import annotations

import torch

from .state import state_add, state_scale, zeros_like


def _trim_one(tau, density):
    """Keep the top-density fraction of entries by absolute value, per tensor."""
    out = {}
    for k, v in tau.items():
        if not torch.is_tensor(v) or v.numel() == 0:
            out[k] = v
            continue
        flat = v.float().reshape(-1)
        n_keep = max(1, int(round(density * flat.numel())))
        if n_keep >= flat.numel():
            out[k] = v.clone()
            continue
        thresh = flat.abs().kthvalue(flat.numel() - n_keep + 1).values
        out[k] = torch.where(v.abs() >= thresh, v, torch.zeros_like(v))
    return out


def _elect_and_merge(trimmed):
    """Elect a sign from the mass of the trimmed vectors, then mean the agreeing entries."""
    keys = [k for k, v in trimmed[0].items() if torch.is_tensor(v)]
    merged = {k: trimmed[0][k] for k in trimmed[0] if k not in keys}
    for k in keys:
        stack = torch.stack([t[k].float() for t in trimmed], 0)  # (T, ...)
        mass = stack.sum(0)
        sign = torch.where(mass >= 0, torch.ones_like(mass), -torch.ones_like(mass))
        agree = (stack * sign) > 0
        denom = agree.sum(0).clamp(min=1)
        val = (stack * agree).sum(0) / denom
        merged[k] = (val * sign).to(trimmed[0][k].dtype)
    return merged


# [listing: ties]
def ties_merge(base, vectors, scales=None, density=0.5, lam=1.0):
    """Trim each task vector, elect a sign, merge agreeing values, add lam * tau to the base."""
    scales = scales or [1.0] * len(vectors)
    trimmed = [_trim_one(state_scale(tau, s), density) for tau, s in zip(vectors, scales)]
    tau = _elect_and_merge(trimmed)
    return state_add(base, state_scale(tau, lam), 1.0, 1.0)
# [/listing]
