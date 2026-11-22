"""Teaching implementations of magnitude, Wanda and N:M pruning."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def nonzero_count(W):
    return int((W.detach() != 0).sum())


def sparsity_of(W):
    n = W.numel()
    return 1.0 - nonzero_count(W) / max(n, 1)


# [listing: wanda-score]
def wanda_scores(weight, act_l2):
    """S_ij = |W_ij| * ||X_j||_2, the Wanda metric, shape (out, in)."""
    W = weight.detach().float()
    a = act_l2.detach().float().to(W.device).reshape(1, -1)
    return W.abs() * a
# [/listing]


def magnitude_scores(weight, act_l2=None):
    """|W_ij|. act_l2 is accepted so the two scorers share a signature."""
    return weight.detach().float().abs()


# [listing: prune-row]
def prune_per_row(weight, scores, sparsity, invert=False):
    """Zero the lowest (or, if invert, highest) scoring weights in each row."""
    W = weight.detach().float().clone()
    k = int(round(sparsity * W.shape[1]))
    if k <= 0:
        return W, 0
    k = min(k, W.shape[1] - 1) if W.shape[1] > 1 else k
    if k <= 0:
        return W, 0
    idx = scores.topk(k, dim=1, largest=invert).indices
    W.scatter_(1, idx, 0.0)
    return W, int((W == 0).sum())
# [/listing]


def prune_nm(weight, scores, n=2, m=4):
    """Keep n of every m consecutive input weights, per output row."""
    W = weight.detach().float().clone()
    out, cin = W.shape
    pad = (m - cin % m) % m
    S = scores
    if pad:
        S = F.pad(S, (0, pad), value=-1e30)
        W = F.pad(W, (0, pad))
    s = S.view(out, -1, m)
    w = W.view(out, -1, m)
    keep = s.topk(n, dim=-1).indices
    mask = torch.zeros_like(s)
    mask.scatter_(-1, keep, 1.0)
    rec = (w * mask).view(out, -1)[:, :cin]
    return rec, int((rec == 0).sum())


def model_sparsity(model, skip=()):
    nz, n = 0, 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip):
            continue
        n += mod.weight.numel()
        nz += nonzero_count(mod.weight)
    return 1.0 - nz / max(n, 1), nz, n


def flops_mlp(hidden=128, intermediate=512, layers=6):
    """Matmul FLOPs (multiply-adds) of the MLP up and down projections, per token."""
    return layers * 2 * hidden * intermediate


def flops_attn(hidden=128, layers=6):
    """QKV plus output projection, per token, ignoring the quadratic attention map."""
    return layers * 4 * hidden * hidden
