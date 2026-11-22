"""LoRA wrappers for Conv2d and Linear layers, plus a merge helper."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoraConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, r=4, alpha=8):
        super().__init__()
        self.conv = conv
        for p in self.conv.parameters():
            p.requires_grad = False
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self.user_scale = 1.0
        self.A = nn.Conv2d(conv.in_channels, r, conv.kernel_size, stride=conv.stride,
                           padding=conv.padding, bias=False)
        self.B = nn.Conv2d(r, conv.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.merged = False

    def delta_weight(self):
        # B is 1x1: (out, r, 1, 1); A is (r, in, k, k).
        a = self.A.weight.view(self.r, -1)
        b = self.B.weight.view(self.B.out_channels, self.r)
        return (self.scale * (b @ a)).view_as(self.conv.weight)

    def forward(self, x):
        y = self.conv(x)
        if self.merged or self.user_scale == 0:
            return y
        return y + self.B(self.A(x)) * (self.scale * self.user_scale)

    def merge(self):
        if not self.merged:
            self.conv.weight.data += self.delta_weight() * self.user_scale
            self.merged = True
        return self

    def unmerge(self):
        if self.merged:
            self.conv.weight.data -= self.delta_weight() * self.user_scale
            self.merged = False
        return self


class LoraLinear(nn.Module):
    def __init__(self, linear: nn.Linear, r=4, alpha=8):
        super().__init__()
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.user_scale = 1.0
        self.A = nn.Linear(linear.in_features, r, bias=False)
        self.B = nn.Linear(r, linear.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.merged = False

    def delta_weight(self):
        return self.scale * (self.B.weight @ self.A.weight)

    def forward(self, x):
        y = self.linear(x)
        if self.merged or self.user_scale == 0:
            return y
        return y + self.B(self.A(x)) * (self.scale * self.user_scale)

    def merge(self):
        if not self.merged:
            self.linear.weight.data += self.delta_weight() * self.user_scale
            self.merged = True
        return self

    def unmerge(self):
        if self.merged:
            self.linear.weight.data -= self.delta_weight() * self.user_scale
            self.merged = False
        return self


def _swap(model, name, new):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def apply_lora(model, r=4, alpha=8, conv=True, linear=True):
    """Freeze the body and wrap Conv2d and Linear modules. Returns wrap count."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if conv and isinstance(mod, nn.Conv2d) and not isinstance(mod, LoraConv2d):
            _swap(model, name, LoraConv2d(mod, r=r, alpha=alpha))
            n += 1
        elif linear and isinstance(mod, nn.Linear) and not isinstance(mod, LoraLinear):
            if name.endswith("stamp_gate") or name.endswith("stamp_gate.linear"):
                continue
            _swap(model, name, LoraLinear(mod, r=r, alpha=alpha))
            n += 1
    return n


def set_lora_scale(model, scale):
    for m in model.modules():
        if hasattr(m, "user_scale"):
            m.user_scale = scale
    return model


def merge_all(model):
    for m in model.modules():
        if hasattr(m, "merge") and hasattr(m, "merged"):
            m.merge()
    return model


def unmerge_all(model):
    for m in model.modules():
        if hasattr(m, "unmerge") and hasattr(m, "merged"):
            m.unmerge()
    return model


def trainable(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return n, n / max(tot, 1)


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if ".A." in k or ".B." in k or k.endswith(".A.weight") or k.endswith(".B.weight")
            or "cond.weight" in k}
