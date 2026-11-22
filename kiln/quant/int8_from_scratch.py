"""Integer quantisation from first principles: scale, zero-point, group size, int8 matmul.

LLM.int8()-style mixed-precision matmul lives here as well: features whose
activation exceeds a threshold stay in 16-bit, and the rest of the product is
an int8 matmul with a per-row and per-column absmax scale.
"""
import math
import torch
import torch.nn.functional as F


def qmax_for(bits, signed=True):
    if signed:
        return (1 << (bits - 1)) - 1, -(1 << (bits - 1))
    return (1 << bits) - 1, 0


def _group_view(x, axis, group):
    """Reshape `axis` into (-1, group), padding if needed. Returns view, pad, restore fn."""
    x = x.detach().to(torch.float32)
    if axis < 0:
        axis += x.ndim
    # Move the grouped axis to the end.
    perm = [i for i in range(x.ndim) if i != axis] + [axis]
    inv = [0] * x.ndim
    for i, p in enumerate(perm):
        inv[p] = i
    moved = x.permute(*perm).contiguous()
    head = moved.shape[:-1]
    n = moved.shape[-1]
    pad = (group - n % group) % group
    if pad:
        moved = F.pad(moved, (0, pad))
    blocks = moved.reshape(*head, -1, group)
    def restore(blocks_out):
        y = blocks_out.reshape(*head, -1)[..., :n]
        return y.permute(*inv).contiguous()
    return blocks, pad, restore


def int_params(x, bits=8, symmetric=True, axis=None, group=None):
    """Return scale (and zero-point) for a tensor, a channel axis, or groups."""
    # [listing: int-params]
    qmax, qmin = qmax_for(bits, signed=True)
    x = x.detach().to(torch.float32)
    if group is not None:
        blocks, _, _ = _group_view(x, 1 if axis is None else axis, group)
        lo, hi = blocks.amin(-1, keepdim=True), blocks.amax(-1, keepdim=True)
    elif axis is not None:
        lo, hi = x.amin(axis, keepdim=True), x.amax(axis, keepdim=True)
    else:
        lo, hi = x.amin(), x.amax()
    if symmetric:
        amax = torch.maximum(hi.abs(), lo.abs()).clamp(min=1e-12)
        return amax / qmax, lo.new_zeros(amax.shape)
    scale = ((hi - lo) / (qmax - qmin)).clamp(min=1e-12)
    zp = torch.round(qmin - lo / scale).clamp(qmin, qmax)
    return scale, zp
# [/listing]


# [listing: quant-int]
def quant_int(x, bits=8, symmetric=True, axis=None, group=None, scale=None, zp=None):
    """Integer-quantise `x` and return codes plus the (scale, zero-point) used."""
    qmax, qmin = qmax_for(bits, signed=True)
    x32 = x.detach().to(torch.float32)
    if scale is None or zp is None:
        scale, zp = int_params(x32, bits, symmetric, axis, group)
    if group is not None:
        axis = 1 if axis is None else axis
        blocks, _, restore = _group_view(x32, axis, group)
        # scale/zp were computed on the same block layout, trailing dim kept.
        q = (blocks / scale + zp).round().clamp(qmin, qmax)
        return q, scale, zp, restore
    q = (x32 / scale + zp).round().clamp(qmin, qmax)
    return q, scale, zp, None
# [/listing]


# [listing: dequant-int]
def dequant_int(q, scale, zp, restore=None, broken=False):
    """Reconstruct floats. `broken=True` adds the zero-point instead of subtracting it."""
    rec = scale * (q + zp) if broken else scale * (q - zp)
    if restore is not None:
        rec = restore(rec)
    return rec
# [/listing]


def roundtrip_int(x, bits=8, symmetric=True, axis=None, group=None, broken=False):
    q, scale, zp, restore = quant_int(x, bits, symmetric, axis, group)
    rec = dequant_int(q, scale, zp, restore, broken=broken).to(x.dtype)
    n = x.numel()
    # Packed elements plus one fp16 scale (and an int8 zp, if any) per group or tensor.
    if group is not None:
        nscale = math.ceil((x.shape[axis if axis is not None else 1]) / group)
        if axis is None:
            nscale = math.ceil(x.shape[1] / group) * x.shape[0]
        else:
            other = x.numel() // x.shape[axis]
            nscale = other * math.ceil(x.shape[axis] / group)
    elif axis is not None:
        nscale = x.shape[axis] if False else x.numel() // x.shape[axis]
        # per-channel: one scale per index of `axis` (broadcast over the other dims)
        nscale = x.shape[axis]
    else:
        nscale = 1
    zp_bytes = 0 if symmetric else nscale
    nbytes = math.ceil(n * bits / 8) + nscale * 2 + zp_bytes
    return rec, nbytes


def rmse(a, b):
    return (a.float() - b.float()).pow(2).mean().sqrt().item()


def quant_int8_matmul(x, W, threshold=6.0):
    """Mixed int8 matmul: outlier features of `x` stay in fp16, the rest in int8."""
    # [listing: llm-int8]
    x32, W32 = x.float(), W.float()
    outlier = (x32.abs() > threshold).any(0)          # (K,)
    y = x32.new_zeros(x32.shape[0], W32.shape[0])
    if outlier.any():
        y = y + x32[:, outlier] @ W32[:, outlier].T
    keep = ~outlier
    if keep.any():
        xs, _ = int_params(x32[:, keep], bits=8, symmetric=True, axis=1)
        ws, _ = int_params(W32[:, keep], bits=8, symmetric=True, axis=1)
        qx = (x32[:, keep] / xs).round().clamp(-127, 127)
        qw = (W32[:, keep] / ws).round().clamp(-127, 127)
        y = y + (qx @ qw.T) * (xs * ws.T)
    return y, int(outlier.sum()), int(outlier.numel())
# [/listing]


def naive_int8_matmul(x, W):
    """Everything in int8, including the outlier columns LLM.int8() would isolate."""
    x32, W32 = x.float(), W.float()
    xs, _ = int_params(x32, bits=8, symmetric=True, axis=1)
    ws, _ = int_params(W32, bits=8, symmetric=True, axis=1)
    qx = (x32 / xs).round().clamp(-127, 127)
    qw = (W32 / ws).round().clamp(-127, 127)
    return (qx @ qw.T) * (xs * ws.T)
