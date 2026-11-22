"""DARE: drop and rescale a task vector (Yu et al., 2023)."""
from __future__ import annotations

import torch

from .state import state_scale


# [listing: dare]
def dare_vector(tau, drop_p=0.5, seed=0):
    """Zero drop_p of the entries at random and rescale the rest by 1/(1-p)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    keep = 1.0 - drop_p
    scale = 1.0 / keep if keep > 0 else 0.0
    for k, v in tau.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        mask = (torch.rand(v.shape, generator=g) >= drop_p).to(v.dtype)
        out[k] = v * mask * scale
    return out
# [/listing]


def dare_many(vectors, drop_p=0.5, seed=0):
    return [dare_vector(t, drop_p=drop_p, seed=seed + i) for i, t in enumerate(vectors)]
