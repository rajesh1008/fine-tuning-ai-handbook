"""Floating-point storage formats used in the Chapter 53 lab, including MXFP4 and NVFP4.

Where PyTorch already has a dtype (fp16, bf16, the two FP8 kinds), a round-trip
is a cast down and a cast back. MXFP4 and NVFP4 are implemented from the
published element tables and block scales, because this box has no Blackwell
tensor cores to run them natively.
"""
import math
import torch

# E2M1 finite magnitudes used by both MXFP4 and NVFP4 (sign bit stored separately).
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

# Named storage dtypes the lab can ask for by string.
FP_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}

BITS = {"fp32": 32, "fp16": 16, "bf16": 16, "fp8_e4m3": 8, "fp8_e5m2": 8,
        "mxfp4": 4, "nvfp4": 4, "int8": 8, "int4": 4, "nf4": 4, "ternary": math.log2(3)}


def bits_per_value(kind):
    return BITS[kind]


def stored_bytes_fp(n, kind, block=None):
    """Packed storage for n values, including the scale table where the format has one."""
    if kind in ("fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2"):
        return n * (BITS[kind] // 8)
    if kind == "mxfp4":
        block = block or 32
        nblocks = math.ceil(n / block)
        return math.ceil(n / 2) + nblocks  # 4-bit elements + E8M0 scales
    if kind == "nvfp4":
        block = block or 16
        nblocks = math.ceil(n / block)
        return math.ceil(n / 2) + nblocks + 4  # 4-bit elements + E4M3 scales + fp32 tensor scale
    raise KeyError(kind)


# [listing: fp-roundtrip]
def quant_fp(x, kind):
    """Cast `x` to a named floating-point dtype and return the low-precision tensor."""
    dt = FP_DTYPES[kind]
    return x.detach().to(dt)


def dequant_fp(q, dtype=torch.float32):
    return q.to(dtype)
# [/listing]


def roundtrip_fp(x, kind):
    if kind in FP_DTYPES:
        rec = dequant_fp(quant_fp(x, kind), x.dtype)
        return rec, stored_bytes_fp(x.numel(), kind)
    if kind == "mxfp4":
        rec, nbytes = quant_mxfp4(x)
        return rec, nbytes
    if kind == "nvfp4":
        rec, nbytes = quant_nvfp4(x)
        return rec, nbytes
    raise KeyError(kind)


def _snap_e2m1(y):
    """Snap a real tensor to signed E2M1 magnitudes, leaving the scale outside."""
    levels = E2M1_LEVELS.to(device=y.device, dtype=torch.float32)
    sign = y.sign()
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    mag = y.abs()
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(-1)
    return sign * levels[idx]


# [listing: mxfp4]
def quant_mxfp4(x, block=32):
    """MXFP4: E2M1 elements, a power-of-two E8M0 scale per block of 32."""
    orig = x.shape
    flat = x.detach().to(torch.float32).reshape(-1)
    pad = (block - flat.numel() % block) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block)
    amax = blocks.abs().amax(-1).clamp(min=1e-12)
    exp = torch.floor(torch.log2(amax / 6.0) + 1e-8)
    scale = torch.pow(2.0, exp).clamp(min=2.0**-126, max=2.0**127)
    rec = (_snap_e2m1(blocks / scale[:, None]) * scale[:, None]).reshape(-1)
    rec = rec[: x.numel()].view(orig).to(x.dtype)
    return rec, stored_bytes_fp(x.numel(), "mxfp4", block)
# [/listing]


# [listing: nvfp4]
def quant_nvfp4(x, block=16):
    """NVFP4: E2M1 elements, an E4M3 scale per block of 16, one fp32 tensor scale."""
    orig = x.shape
    flat = x.detach().to(torch.float32).reshape(-1)
    tensor_scale = flat.abs().amax().clamp(min=1e-12) / 6.0
    y = flat / tensor_scale
    pad = (block - y.numel() % block) % block
    if pad:
        y = torch.cat([y, y.new_zeros(pad)])
    blocks = y.view(-1, block)
    amax = blocks.abs().amax(-1).clamp(min=1e-12)
    scale = (amax / 6.0).to(torch.float8_e4m3fn).to(torch.float32).clamp(min=1e-8)
    rec = _snap_e2m1(blocks / scale[:, None]) * scale[:, None]
    rec = (rec.reshape(-1)[: x.numel()] * tensor_scale).view(orig).to(x.dtype)
    return rec, stored_bytes_fp(x.numel(), "nvfp4", block)
# [/listing]


def rmse(a, b):
    return (a.float() - b.float()).pow(2).mean().sqrt().item()


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


# [listing: q4-0]
def quant_q4_0(x, block=32):
    """ggml Q4_0: a shared fp16 absmax scale on each block of 32, codes in [-8, 7]."""
    orig = x.shape
    flat = x.detach().to(torch.float32).reshape(-1)
    pad = (block - flat.numel() % block) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block)
    scale = (blocks.abs().amax(-1) / 8.0).clamp(min=1e-12)
    q = (blocks / scale[:, None]).round().clamp(-8, 7)
    rec = (q * scale[:, None]).reshape(-1)[: x.numel()].view(orig).to(x.dtype)
    nblocks = blocks.shape[0]
    nbytes = (x.numel() // 2) + nblocks * 2  # packed nibbles + fp16 scale
    return rec, nbytes
# [/listing]
