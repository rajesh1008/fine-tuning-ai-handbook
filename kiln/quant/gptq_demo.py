"""A compact GPTQ implementation (Frantar et al., 2022) for the Chapter 53 lab.

The algorithm quantises one column at a time and pushes the residual error into
the remaining columns, using the inverse of the layer's input Hessian. The
Cholesky form below follows the official reference implementation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .int8_from_scratch import dequant_int, int_params, quant_int


def _dampen_and_invert(H, damp=0.01):
    """Return the upper Cholesky factor of (H + damp * mean(diag(H)) I)^{-1}."""
    dead = torch.diag(H) == 0
    d = damp
    for _ in range(8):
        H2 = H.clone()
        H2[dead, dead] = 1.0
        H2.diagonal().add_(d * H2.diagonal().mean().clamp(min=1e-8))
        try:
            L = torch.linalg.cholesky(H2)
            Hinv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(Hinv, upper=True), dead
        except RuntimeError:
            d *= 2
    # Last resort: diagonal Hessian.
    diag = H.diagonal().clamp(min=1e-8)
    return torch.diag(diag.rsqrt()), dead


@torch.no_grad()
def gptq_linear(W, H, bits=4, group=128, symmetric=True, damp=0.01):
    """Quantise weight W (out, in) with Hessian H (in, in). Returns the reconstruction."""
    W = W.detach().to(torch.float32).clone()
    Q = torch.zeros_like(W)
    Hinv, dead = _dampen_and_invert(H, damp)
    W[:, dead] = 0
    cols = W.shape[1]
    # [listing: gptq-column]
    for i1 in range(0, cols, group):
        i2 = min(i1 + group, cols)
        scale, zp = int_params(W[:, i1:i2], bits=bits, symmetric=symmetric, axis=1)
        Err = W.new_zeros(W.shape[0], i2 - i1)
        for i in range(i1, i2):
            qi = dequant_int(*quant_int(W[:, i:i + 1], bits=bits, symmetric=symmetric,
                                       scale=scale, zp=zp)[:3]).reshape(-1)
            Q[:, i] = qi
            err = (W[:, i] - qi) / Hinv[i, i]
            Err[:, i - i1] = err
            W[:, i:i2] -= err.unsqueeze(1) * Hinv[i, i:i2].unsqueeze(0)
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    # [/listing]
    return Q


@torch.no_grad()
def collect_hessians(model, batches, linear_pred=None):
    """Accumulate H = X^T X for every nn.Linear, by hooking the layer inputs.

    `batches` is an iterable of input-id tensors, each (B, T). `linear_pred`, if
    given, selects which modules to hook; the default is every nn.Linear.
    """
    hooks, acc = [], {}

    def make(name, mod):
        def hook(_m, inp, _out):
            x = inp[0].detach().to(torch.float32)
            x = x.reshape(-1, x.shape[-1])
            if name not in acc:
                acc[name] = x.new_zeros(x.shape[1], x.shape[1])
            acc[name] += x.T @ x
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (linear_pred is None or linear_pred(name, mod)):
            hooks.append(mod.register_forward_hook(make(name, mod)))
    model.eval()
    for ids in batches:
        _ = model(ids)
    for h in hooks:
        h.remove()
    return acc


@torch.no_grad()
def gptq_model(model, hessians, bits=4, group=128, symmetric=True, skip=None):
    """Replace each hooked Linear's weight with its GPTQ reconstruction, in place."""
    skip = skip or ()
    n = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name not in hessians:
            continue
        if any(s in name for s in skip):
            continue
        Q = gptq_linear(mod.weight.data, hessians[name], bits=bits, group=group,
                        symmetric=symmetric)
        mod.weight.data.copy_(Q.to(mod.weight.dtype))
        n += 1
    return n
