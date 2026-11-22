"""Merge an adapter into its base, check parity, and refuse a 4-bit requantised merge.

Chapter 22 packaged the adapter and showed that a QLoRA merge which
requantises the residual is not the same artefact as a dense fp32 merge.
This module is the shipping-facing wrapper: it exposes the merge equation,
a logit-parity check, and a single `verify_merge` entry point used in
Chapter 54.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
from .package import merge_dense, merge_requantize, delta_norm
from .parity_test import logits_on, max_abs_diff
from kiln.peft.lora_from_scratch import LoraLinear
from kiln.peft.qlora import QLoraLinear


# [listing: merge-eq]
def residual_of(mod):
    """The dense update that merge() will add: scale * B @ A."""
    return mod.delta().detach()
# [/listing]


def merge_equation_errors(model):
    """Max and RMSE of (scale * B A) against each adapter's delta(), in fp32."""
    max_err, sse, n = 0.0, 0.0, 0
    rows = []
    for name, mod in model.named_modules():
        if not isinstance(mod, (LoraLinear, QLoraLinear)) or getattr(mod, "r", 0) == 0:
            continue
        if isinstance(mod, LoraLinear):
            hand = (mod.scale * (mod.B @ mod.A)).detach().float()
        else:
            hand = mod.delta().detach().float()
        ref = residual_of(mod).float()
        err = (hand - ref).abs().max().item()
        max_err = max(max_err, err)
        sse += float((hand - ref).pow(2).sum())
        n += int(hand.numel())
        rows.append((name, err, float(hand.pow(2).sum().sqrt()), int(hand.numel())))
    rmse = math.sqrt(sse / max(n, 1))
    return {"max_abs": max_err, "rmse": rmse, "n": n, "layers": len(rows), "rows": rows}


@torch.no_grad()
def parity(left, right, tok, text):
    """Logit gap and argmax agreement between two models on one probe."""
    a = logits_on(left, tok, text)
    b = logits_on(right, tok, text)
    t = min(a.shape[1], b.shape[1])
    a, b = a[:, :t], b[:, :t]
    return {
        "logit_max": float((a - b).abs().max()),
        "logit_rmse": float((a - b).pow(2).mean().sqrt()),
        "argmax": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
    }


# [listing: verify-merge]
def verify_merge(unmerged, merged, tok, text, max_gap=0.05):
    """Refuse a merge whose probe logits have walked farther than max_gap."""
    report = parity(unmerged, merged, tok, text)
    report["ok"] = report["logit_max"] <= max_gap
    return report
# [/listing]


def count_adapters(model):
    n, params = 0, 0
    for _, mod in model.named_modules():
        if isinstance(mod, (LoraLinear, QLoraLinear)) and getattr(mod, "r", 0) > 0:
            n += 1
            if hasattr(mod, "A"):
                params += mod.A.numel() + mod.B.numel()
    return n, params


def dense_and_adapter_bytes(model, adapter_file_bytes=None):
    """Whole-model fp32 bytes vs the adapter residual, plus an optional file size."""
    dense = sum(p.numel() * 4 for p in model.parameters())
    _, resid = count_adapters(model)
    # residual parameters are 2 * r * (in+out)/2 = r*(in+out) per layer; already counted
    return {
        "dense_fp32_bytes": dense,
        "adapter_param_bytes": resid * 4,
        "adapter_file_bytes": adapter_file_bytes,
    }
