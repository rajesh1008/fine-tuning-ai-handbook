"""RoPE scaling methods for Wren: raw extrapolation, position interpolation, NTK-aware, YaRN."""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch

import kiln.wren as wren

BASE = 10000.0
OLD_CTX = 128
ALPHA = 1.0
BETA = 32.0


def _inv_freq(d, device, base=BASE):
    return 1.0 / (base ** (torch.arange(0, d, 2, device=device).float() / d))


def _rotate(x, pos, inv, attn_scale=1.0):
    # x: (..., T, d), pos: (T,), inv: (d/2,)
    ang = pos[:, None].float() * inv[None, :]
    cos, sin = ang.cos() * attn_scale, ang.sin() * attn_scale
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


def yarn_inv_freq(d, device, scale, old_ctx=OLD_CTX, alpha=ALPHA, beta=BETA, base=BASE):
    """NTK-by-parts: interpolate high frequencies, leave low frequencies alone."""
    # [listing: yarn-parts]
    inv_extra = _inv_freq(d, device, base)
    inv_inter = inv_extra / scale
    # r_i = old_ctx / wavelength_i, wavelength = 2π / θ
    lam = 2 * math.pi / inv_extra
    r = old_ctx / lam
    gamma = torch.clamp((r - alpha) / max(beta - alpha, 1e-6), 0.0, 1.0)
    return (1.0 - gamma) * inv_extra + gamma * inv_inter
    # [/listing]


def make_rope(method, new_ctx, old_ctx=OLD_CTX):
    """Return a drop-in replacement for kiln.wren.rope."""
    scale = max(new_ctx, old_ctx) / float(old_ctx)
    method = method.lower()

    def rope(x, pos):
        d = x.shape[-1]
        device = x.device
        if method in ("raw", "none", "base"):
            return _rotate(x, pos, _inv_freq(d, device), 1.0)
        if method == "pi":
            pos = pos.float() / scale
            return _rotate(x, pos, _inv_freq(d, device), 1.0)
        if method == "ntk":
            base = BASE * (scale ** (d / max(d - 2, 1)))
            return _rotate(x, pos, _inv_freq(d, device, base), 1.0)
        if method in ("yarn", "yarn_inv_t"):
            inv = yarn_inv_freq(d, device, scale, old_ctx)
            t = 0.1 * math.log(scale) + 1.0 if scale > 1 else 1.0
            # Honest YaRN scales Q/K by t^{-1/2}. The injected failure inverts it.
            attn = (t if method == "yarn_inv_t" else 1.0 / t) ** 0.5
            return _rotate(x, pos, inv, attn)
        raise ValueError(f"unknown rope method {method}")

    rope.method = method
    rope.scale = scale
    rope.new_ctx = new_ctx
    return rope


@contextmanager
def use_rope(method, new_ctx, old_ctx=OLD_CTX):
    previous = wren.rope
    wren.rope = make_rope(method, new_ctx, old_ctx)
    try:
        yield wren.rope
    finally:
        wren.rope = previous
