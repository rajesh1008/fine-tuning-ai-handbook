"""Spherical linear interpolation between two state dicts."""
from __future__ import annotations

import math

import torch


# [listing: slerp]
def slerp_tensor(a, b, t, eps=1e-6):
    """Walk the short arc between unit vectors a and b; fall back to a lerp if they align."""
    fa, fb = a.float().reshape(-1), b.float().reshape(-1)
    na, nb = fa.norm(), fb.norm()
    if float(na) < eps or float(nb) < eps:
        return ((1 - t) * a + t * b)
    ua, ub = fa / na, fb / nb
    cos = float(torch.clamp(ua.dot(ub), -1.0, 1.0))
    omega = math.acos(cos)
    if abs(omega) < eps:
        return ((1 - t) * a + t * b)
    so = math.sin(omega)
    w0 = math.sin((1 - t) * omega) / so
    w1 = math.sin(t * omega) / so
    return (w0 * a.float() + w1 * b.float()).to(a.dtype).reshape(a.shape)
# [/listing]


def slerp_states(a, b, t):
    out = {}
    for k, va in a.items():
        vb = b.get(k)
        if torch.is_tensor(va) and torch.is_tensor(vb) and va.shape == vb.shape:
            out[k] = slerp_tensor(va, vb, t)
        else:
            out[k] = va.clone() if torch.is_tensor(va) else va
    return out
