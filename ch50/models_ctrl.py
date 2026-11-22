"""A tiny ControlNet-style branch added at the UNet stem."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ch49_compat import TinyUNet, UNetConfig, c49models




class StudioUNet(TinyUNet):
    """TinyUNet plus a token-gated spatial stamp, standing in for cross-attention."""

    def __init__(self, c=None):
        super().__init__(c)
        ch, td = self.c.ch, self.c.time_dim
        self.stamps = nn.Parameter(torch.zeros(2, ch, 16, 16))
        nn.init.normal_(self.stamps, mean=0.0, std=0.02)
        self.stamp_gate = nn.Linear(td, 2)
        nn.init.zeros_(self.stamp_gate.weight)
        nn.init.constant_(self.stamp_gate.bias, -4.0)

    def apply_stamp(self, h, cond):
        # [listing: token-stamp]
        if cond is None:
            return h
        gate = torch.sigmoid(self.stamp_gate(self.cond(cond)))
        return h + torch.einsum("bk,kchw->bchw", gate, self.stamps)
        # [/listing]

    def forward(self, x, t, cond=None, t_is_frac=False):
        if t_is_frac:
            te = c49models.sinusoidal_time(t * 1000.0, self.c.time_dim)
        else:
            te = c49models.sinusoidal_time(t.float(), self.c.time_dim)
        emb = self.time_mlp(te)
        if cond is not None:
            emb = emb + self.cond(cond)
        h = self.apply_stamp(self.in_conv(x), cond)
        skips = []
        for blk in self.down:
            h = blk(h, emb)
            skips.append(h)
        h = self.down_s(h)
        h = self.mid(h, emb)
        h = self.up_s(h)
        for blk in self.up:
            h = h + skips.pop()
            h = blk(h, emb)
        return self.out(h)

class TinyControl(nn.Module):
    """Zero-initialised residual branch that reads a laterality control map."""

    def __init__(self, ch=16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.SiLU(),
        )
        self.zero = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.zero.weight)
        nn.init.zeros_(self.zero.bias)

    def forward(self, ctrl):
        # [listing: zero-conv]
        return self.zero(self.enc(ctrl))
        # [/listing]

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class ControlledUNet(nn.Module):
    """The Chapter 49 UNet plus a control residual after the stem convolution."""

    def __init__(self, unet, control: TinyControl):
        super().__init__()
        self.unet = unet
        self.control = control

    def forward(self, x, t, cond=None, t_is_frac=False, ctrl=None):
        u = self.unet
        if t_is_frac:
            from ch49_compat import c49models
            te = c49models.sinusoidal_time(t * 1000.0, u.c.time_dim)
        else:
            from ch49_compat import c49models
            te = c49models.sinusoidal_time(t.float(), u.c.time_dim)
        emb = u.time_mlp(te)
        if cond is not None:
            emb = emb + u.cond(cond)
        h = u.in_conv(x)
        if hasattr(u, "apply_stamp"):
            h = u.apply_stamp(h, cond)
        if ctrl is not None:
            h = h + self.control(ctrl)
        skips = []
        for blk in u.down:
            h = blk(h, emb)
            skips.append(h)
        h = u.down_s(h)
        h = u.mid(h, emb)
        h = u.up_s(h)
        for blk in u.up:
            h = h + skips.pop()
            h = blk(h, emb)
        return u.out(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
