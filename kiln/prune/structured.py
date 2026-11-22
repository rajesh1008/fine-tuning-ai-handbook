"""Structured width, depth and head pruning for a GPT-NeoX-style Scribe."""
from __future__ import annotations
import torch
import torch.nn as nn


class SkipLayer(nn.Module):
    """A depth-pruned block: the residual path is the identity."""

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


def shrink_linear(src, keep_out=None, keep_in=None):
    """Build a new Linear that keeps a subset of output and/or input channels."""
    W = src.weight.detach()
    b = None if src.bias is None else src.bias.detach()
    if keep_out is not None:
        W = W[keep_out]
        if b is not None:
            b = b[keep_out]
    if keep_in is not None:
        W = W[:, keep_in]
    out, cin = W.shape
    dst = nn.Linear(cin, out, bias=b is not None)
    dst.weight.data.copy_(W)
    if b is not None:
        dst.bias.data.copy_(b)
    return dst


# [listing: mlp-width]
def prune_mlp_width(layer, keep_idx):
    """Keep a subset of the MLP intermediate channels, shrinking both maps."""
    up = layer.mlp.dense_h_to_4h
    down = layer.mlp.dense_4h_to_h
    layer.mlp.dense_h_to_4h = shrink_linear(up, keep_out=keep_idx)
    layer.mlp.dense_4h_to_h = shrink_linear(down, keep_in=keep_idx)
    return int(keep_idx.numel())
# [/listing]


def mlp_channel_scores(layer, act_l2=None):
    """Importance of each intermediate channel: row-L2 of the up-projection, times act if given."""
    W = layer.mlp.dense_h_to_4h.weight.detach().float()
    score = W.pow(2).sum(1).sqrt()
    if act_l2 is not None:
        a = act_l2.detach().float().to(W.device).reshape(-1)
        if a.numel() == W.shape[1]:
            score = (W.abs() * a.unsqueeze(0)).pow(2).sum(1).sqrt()
    return score


def prune_mlp_width_frac(model, frac_keep, acts=None, skip_layers=()):
    kept = []
    for i, layer in enumerate(model.gpt_neox.layers):
        if i in skip_layers:
            continue
        name = f"gpt_neox.layers.{i}.mlp.dense_h_to_4h"
        scores = mlp_channel_scores(layer, (acts or {}).get(name))
        k = max(1, int(round(frac_keep * scores.numel())))
        idx = torch.sort(scores.topk(k, largest=True).indices).values
        prune_mlp_width(layer, idx)
        kept.append(int(k))
    return kept


def drop_layers(model, indices):
    """Replace named decoder blocks with an identity skip."""
    for i in indices:
        model.gpt_neox.layers[i] = SkipLayer()
    return list(indices)


def prune_attention_heads(layer, drop_heads):
    """Drop whole heads from a fused GPT-NeoX QKV map and the output projection."""
    attn = layer.attention
    hs = attn.head_size
    qkv = attn.query_key_value
    n_heads = qkv.out_features // (3 * hs)
    keep = [h for h in range(n_heads) if h not in set(drop_heads)]
    # QKV is packed as [q,k,v] per head, 3*hs rows each.
    rows = []
    for h in keep:
        rows.extend(range(h * 3 * hs, (h + 1) * 3 * hs))
    cols = []
    for h in keep:
        cols.extend(range(h * hs, (h + 1) * hs))
    rows = torch.tensor(rows, dtype=torch.long)
    cols = torch.tensor(cols, dtype=torch.long)
    attn.query_key_value = shrink_linear(qkv, keep_out=rows)
    attn.dense = shrink_linear(attn.dense, keep_in=cols)
    return len(keep)


def layer_weight_energy(layer):
    """Sum of squared body weights, used as a cheap depth-ranking score."""
    tot = 0.0
    for p in layer.parameters():
        tot += float(p.detach().float().pow(2).sum())
    return tot
