"""Model soups: a uniform or weighted average of compatible checkpoints (Wortsman et al., 2022)."""
from __future__ import annotations

import torch

from .state import zeros_like


def soup(states, weights=None):
    """Average state dicts. weights default to uniform 1/n."""
    if not states:
        raise ValueError("need at least one state")
    n = len(states)
    weights = list(weights) if weights is not None else [1.0 / n] * n
    s = sum(weights)
    weights = [w / s for w in weights]
    out = zeros_like(states[0])
    for st, w in zip(states, weights):
        for k, v in st.items():
            if torch.is_tensor(v):
                out[k] = out[k] + w * v
            else:
                out[k] = v
    return out
