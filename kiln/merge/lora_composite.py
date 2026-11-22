"""Compose LoRA deltas on a shared frozen base, without a second training run.

Merging a *single* LoRA into its base, and the 4-bit trap, are Chapter 54.
This module adds two (or more) LoRA deltas onto the same base weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kiln.peft.lora_from_scratch import LoraLinear


def lora_delta(module: LoraLinear):
    """The dense update scale * B @ A, the same term Chapter 54 folds into W."""
    return module.scale * (module.B @ module.A)


def named_loras(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoraLinear)]


# [listing: lora-sum]
def add_lora_deltas(base_model, adapter_models, scales=None):
    """W' = W + sum_i scales_i * (scale_i B_i A_i) on matching LoraLinear modules."""
    scales = scales or [1.0] * len(adapter_models)
    out = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    # We write into the dense base weight names, so adapters must be unmerged.
    for ad, s in zip(adapter_models, scales):
        for name, mod in named_loras(ad):
            parent, _, leaf = name.rpartition(".")
            # LoraLinear stores the frozen base as `.weight`.
            key = f"{name}.weight" if f"{name}.weight" in out else None
            # After a dense merge the key is the original linear weight.
            if key is None:
                continue
            out[key] = out[key] + s * lora_delta(mod).to(out[key].dtype)
    return out
# [/listing]


def collect_deltas(adapter_model):
    """Map LoraLinear module name -> dense delta tensor."""
    return {n: lora_delta(m).detach().cpu().clone() for n, m in named_loras(adapter_model)}
