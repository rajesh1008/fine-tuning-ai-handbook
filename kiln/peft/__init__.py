"""Parameter-efficient fine-tuning primitives, starting with LoRA in Chapter 18."""
from .lora_from_scratch import (
    ALL_LINEAR, ATTENTION, LoraLinear, VeraBank, VeraLinear, apply_lora, apply_vera,
    make_loraplus, merge_all, scaling, trainable, unmerge_all,
)
from .qlora import (
    DoraLinear, GaLoreAdamW, IA3FFN, IA3QKV, INT4, NF4, PagedAdamW, PrefixAttention,
    PromptedModel, QLoraLinear, apply_dora, apply_ia3, apply_prefix, apply_prompt,
    apply_qlora, dequantize, envelope_70b, freeze_all_but_layers, layer_snr,
    memory_report, quantize, spectrum_select, stored_bytes,
)

__all__ = [
    "ALL_LINEAR", "ATTENTION", "DoraLinear", "GaLoreAdamW", "IA3FFN", "IA3QKV",
    "INT4", "LoraLinear", "NF4", "PagedAdamW", "PrefixAttention", "PromptedModel",
    "QLoraLinear", "VeraBank", "VeraLinear", "apply_dora", "apply_ia3", "apply_lora",
    "apply_prefix", "apply_prompt", "apply_qlora", "apply_vera", "dequantize",
    "envelope_70b", "freeze_all_but_layers", "layer_snr", "make_loraplus",
    "memory_report", "merge_all", "quantize", "scaling", "spectrum_select",
    "stored_bytes", "trainable", "unmerge_all",
]
