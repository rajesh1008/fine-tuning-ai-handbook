"""Post-training quantisation primitives for Chapter 53.

Formats and integer maps are implemented from scratch so a reader can see every
scale, zero-point and codebook. GPTQ and AWQ live in sibling modules. The NF4
path from Chapter 19 is reused, not reimplemented.
"""
from .formats import (
    E2M1_LEVELS, bits_per_value, dequant_fp, quant_fp, quant_mxfp4, quant_nvfp4,
    quant_q4_0, roundtrip_fp, stored_bytes_fp,
)
from .int8_from_scratch import (
    dequant_int, int_params, quant_int, quant_int8_matmul, roundtrip_int,
)
from .gptq_demo import collect_hessians, gptq_linear, gptq_model
from .kquant import quant_block, stored_bytes as kquant_stored, apply_model as apply_kquant, mixed_kind, BITS as KQUANT_BITS, QK
from .awq_demo import (
    apply_smoothquant, awq_linear, awq_model, collect_act_maxes,
    collect_act_scales, smooth_scales,
)

__all__ = [
    "E2M1_LEVELS", "awq_linear", "awq_model", "bits_per_value", "collect_act_scales",
    "collect_hessians", "dequant_fp", "dequant_int", "gptq_linear", "gptq_model",
    "int_params", "quant_fp", "quant_int", "quant_int8_matmul", "quant_mxfp4",
    "quant_nvfp4", "quant_q4_0", "roundtrip_fp", "roundtrip_int", "stored_bytes_fp",
    "apply_smoothquant", "collect_act_maxes", "smooth_scales", "quant_block", "kquant_stored", "apply_kquant", "mixed_kind", "KQUANT_BITS", "QK",
]
