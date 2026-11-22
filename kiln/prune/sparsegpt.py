"""A teaching SparseGPT pass: Hessian-weighted prune, then an OBS update."""
from __future__ import annotations
import torch
from kiln.quant.gptq_demo import _dampen_and_invert


# [listing: sparsegpt-block]
def _mask_block(W, Hinv, i1, i2, sparsity, invert=False):
    """Zero the lowest Hessian-weighted scores in a column-block, per row."""
    diag = Hinv.diag()[i1:i2].clamp(min=1e-8)
    scores = (W[:, i1:i2] ** 2) / diag.unsqueeze(0)
    k = int(round(sparsity * (i2 - i1)))
    if k <= 0:
        return None
    idx = scores.topk(k, dim=1, largest=invert).indices + i1
    W.scatter_(1, idx, 0.0)
    return idx
# [/listing]


@torch.no_grad()
def sparsegpt_linear(weight, hessian, sparsity=0.5, block=64, invert=False):
    """Prune `sparsity` of each row in column-blocks and push the residual."""
    W = weight.detach().float().clone()
    orig = weight.detach().float()
    Hinv, dead = _dampen_and_invert(hessian.detach().float())
    W[:, dead] = 0
    cols = W.shape[1]
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        idx = _mask_block(W, Hinv, i1, i2, sparsity, invert=invert)
        err = W.new_zeros(W.shape[0], i2 - i1)
        for i in range(i1, i2):
            qi = W[:, i].clone()
            e = (orig[:, i] - qi) / Hinv[i, i].clamp(min=1e-8)
            err[:, i - i1] = e
            W[:, i:i2] = W[:, i:i2] - e.unsqueeze(1) * Hinv[i, i:i2].unsqueeze(0)
            W[:, i] = qi
        W[:, i2:] = W[:, i2:] - err @ Hinv[i1:i2, i2:]
        if idx is not None:
            W.scatter_(1, idx, 0.0)
    return W
