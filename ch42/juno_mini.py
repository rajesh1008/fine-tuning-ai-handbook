"""Juno Mini at lab scale: a smaller Wren with the same byte vocabulary.

Juniper's intended tablet student is a 1B-parameter model. This box cannot
train a 1B model, so the lab compresses a 771,200-parameter mid-annealed
teacher into this 155,072-parameter student. The same byte vocabulary lets
us read teacher logits; a hosted sequence API cannot.
"""
from __future__ import annotations

from kiln.wren import Wren, WrenConfig

# Official lab-scale Mini: width 64, three layers, four query heads.
MINI_KW = dict(vocab=256, ctx=128, d=64, n_layer=3, n_head=4, n_kv_head=2, ffn_mult=2.75)


# [listing: juno-mini]
def make_mini(seed=42):
    """Juno Mini at lab scale: same byte vocabulary, about one fifth of Wren's parameters."""
    import torch
    torch.manual_seed(seed)
    model = Wren(WrenConfig(**MINI_KW))
    model.train()
    return model
# [/listing]


def mini_n_params():
    return make_mini().n_params()
