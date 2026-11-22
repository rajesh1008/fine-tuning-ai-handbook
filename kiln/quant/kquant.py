"""Teaching K-quants and importance-weighted packing, used from Chapter 54.

These reconstructions follow the llama.cpp super-block idea (256 weights,
sub-blocks of 32, mixed bit-widths for the _M variants). They are not
byte-identical llama.cpp packers, and the chapter does not claim they are.
"""
from __future__ import annotations
import math
import torch

QK = 256
SUB = 32
NSUB = QK // SUB

# bits per weight, ignoring scale bytes, for the element grid
BITS = {
    "q8_0": 8,
    "q6_k": 6,
    "q5_k": 5,
    "q4_k": 4,
    "q4_0": 4,
    "q3_k": 3,
    "q2_k": 2,
}

# tensors that Q4_K_M / Q5_K_M / Q3_K_M keep on a finer grid in llama.cpp
M_FINE = ("attention.dense", "mlp.dense_4h_to_h", "attn.out", "ffn_down")


def _qmax(bits, asymmetric=False):
    if asymmetric:
        return (1 << bits) - 1, 0
    return (1 << (bits - 1)) - 1, -(1 << (bits - 1))


def stored_bytes(n, kind):
    """Packed size for n weights, including per-sub-block scale bytes."""
    nblk = (n + QK - 1) // QK
    bits = BITS[kind]
    # 256 * bits/8 element bytes + 2 bytes fp16 scale per sub-block of 32
    # (8 sub-blocks per super-block). Q4_0 uses a single fp16 scale per 32.
    if kind == "q4_0" or kind == "q8_0":
        blk = 32
        n32 = (n + blk - 1) // blk
        scale = 2 * n32
        data = (n32 * blk * bits + 7) // 8
        return scale + data
    scale = 2 * nblk * NSUB  # fp16 scale per sub-block
    data = (nblk * QK * bits + 7) // 8
    return int(scale + data)


def _importance_for(W, importance):
    """Broadcast a per-input-channel importance to the weight shape (out, in)."""
    if importance is None:
        return torch.ones(W.shape[1], dtype=torch.float32, device=W.device)
    imp = importance.detach().float().flatten()
    if imp.numel() == W.shape[1]:
        return imp
    if imp.numel() == W.shape[0]:
        return imp  # caller should pass the right axis; handled in apply
    return torch.ones(W.shape[1], dtype=torch.float32, device=W.device)


def _pack_group(w, bits, imp, asymmetric=False):
    """Importance-weighted round-to-nearest on a 1-d group, with a residual scale."""
    w = w.float()
    qmax, qmin = _qmax(bits, asymmetric=asymmetric)
    # Weighted absmax gives a stable first scale; importance lifts loud columns.
    wt = (imp if imp is not None else torch.ones_like(w)).clamp(min=1e-12)
    if asymmetric:
        wmin = w.min()
        wmax = w.max()
        # expand the range slightly toward important values
        span = (wmax - wmin).clamp(min=1e-12)
        s = span / max(qmax - qmin, 1)
        z = qmin - (wmin / s)
        z = z.round().clamp(qmin, qmax)
        q = ((w / s) + z).round().clamp(qmin, qmax)
        # refine scale on the weighted residual
        qz = q - z
        denom = (wt * qz * qz).sum().clamp(min=1e-12)
        s = (wt * w * qz).sum() / denom
        rec = s * qz
        return rec, s, z, q
    amax = (w.abs() * wt.sqrt()).max().clamp(min=1e-12)
    # fall back to plain absmax if the weighted max is degenerate
    amax = torch.maximum(amax, w.abs().max().clamp(min=1e-12))
    s = amax / qmax
    q = (w / s).round().clamp(qmin, qmax)
    denom = (wt * q * q).sum().clamp(min=1e-12)
    s = (wt * w * q).sum() / denom
    s = torch.where(s.abs() < 1e-12, amax / qmax, s)
    rec = s * q
    return rec, s, torch.zeros((), dtype=w.dtype), q


def quant_block(W, kind="q4_k", importance=None, axis=1):
    """Reconstruct W under a K-quant (or Q4_0 / Q8_0) grid.

    importance, if given, is a vector over the input (axis=1) or output
    (axis=0) channels and weights the scale choice inside each sub-block.
    """
    Wf = W.detach().float()
    shape = Wf.shape
    bits = BITS[kind]
    asymmetric = kind in ("q4_k", "q5_k", "q3_k")  # mins live on these grids
    if kind == "q4_0":
        asymmetric = False
        blk = 32
    elif kind == "q8_0":
        asymmetric = False
        blk = 32
    else:
        blk = SUB
    flat = Wf.reshape(-1)
    n = flat.numel()
    pad = (blk - n % blk) % blk
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)])
    rec = torch.zeros_like(flat)
    # importance over the last dim of the original 2-d weight, tiled
    if Wf.ndim == 2 and importance is not None:
        imp_vec = _importance_for(Wf, importance)
        if imp_vec.numel() == Wf.shape[1]:
            # tile across rows
            imp_flat = imp_vec.unsqueeze(0).expand(Wf.shape[0], -1).reshape(-1)
        else:
            imp_flat = imp_vec.unsqueeze(1).expand(-1, Wf.shape[1]).reshape(-1)
        if pad:
            imp_flat = torch.cat([imp_flat, torch.ones(pad, dtype=imp_flat.dtype)])
    else:
        imp_flat = torch.ones_like(flat)
    for i in range(0, flat.numel(), blk):
        rec[i:i + blk], *_ = _pack_group(flat[i:i + blk], bits, imp_flat[i:i + blk],
                                         asymmetric=asymmetric)
    rec = rec[:n].reshape(shape)
    return rec, stored_bytes(n, kind)


def mixed_kind(name, base="q4_k"):
    """Q4_K_M-style: keep a short list of projection maps on a 6-bit grid."""
    if any(t in name for t in M_FINE) and base.startswith("q"):
        if base in ("q4_k", "q3_k", "q2_k"):
            return "q6_k"
        if base == "q5_k":
            return "q6_k"
    return base


def apply_model(model, kind="q4_k", imatrix=None, mixed=False, skip=(),
                fn_skip=None):
    """Replace selected Linear weights with a K-quant reconstruction.

    Returns (n_layers, packed_bytes, weight_rmse, n_weights).
    """
    import torch.nn as nn
    n, packed, err, count = 0, 0, 0.0, 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name for s in skip):
            continue
        if fn_skip and fn_skip(name):
            continue
        k = mixed_kind(name, kind) if mixed else kind
        imp = None
        if imatrix is not None:
            imp = imatrix.get(name)
        W = mod.weight.data
        rec, nbytes = quant_block(W, kind=k, importance=imp)
        err += float((W.float() - rec).pow(2).sum())
        count += W.numel()
        packed += int(nbytes)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        n += 1
    rmse = math.sqrt(err / max(count, 1))
    return n, packed, rmse, count
