"""State-dict helpers shared by every merge method."""
from __future__ import annotations

import copy

import torch


def copy_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_of(sd):
    return {k: v.detach().cpu().clone() if torch.is_tensor(v) else v for k, v in sd.items()}


def _ok(a, b):
    keys = [k for k in a if k in b and torch.is_tensor(a[k]) and torch.is_tensor(b[k]) and a[k].shape == b[k].shape]
    return keys


def state_add(a, b, alpha=1.0, beta=1.0):
    out = {}
    for k in a:
        if k in b and torch.is_tensor(a[k]) and torch.is_tensor(b[k]):
            out[k] = alpha * a[k] + beta * b[k]
        else:
            out[k] = a[k].clone() if torch.is_tensor(a[k]) else a[k]
    return out


def state_sub(a, b):
    return state_add(a, b, 1.0, -1.0)


def state_scale(a, s):
    return {k: (s * v if torch.is_tensor(v) else v) for k, v in a.items()}


def tensor_dot(a, b):
    tot = 0.0
    n = 0
    for k in _ok(a, b):
        tot += float((a[k].float().reshape(-1) * b[k].float().reshape(-1)).sum())
        n += a[k].numel()
    return tot, n


def tensor_norm(a):
    tot = 0.0
    for v in a.values():
        if torch.is_tensor(v):
            tot += float(v.float().pow(2).sum())
    return tot ** 0.5


def apply_to_model(model, state):
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def zeros_like(a):
    return {k: (torch.zeros_like(v) if torch.is_tensor(v) else v) for k, v in a.items()}
