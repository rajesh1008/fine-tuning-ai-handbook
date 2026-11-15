"""VRAM estimates for training and serving (Chapter 8).

Rules of thumb, stated as code so they can be argued with:
weights = params x bytes/param; gradients only for trainable params;
AdamW keeps two fp32 moments (8 bytes) per trainable param, plus an fp32
master copy (4 bytes) under mixed precision; activations scale with
batch x seq x hidden x layers, cut by gradient checkpointing."""
from dataclasses import dataclass

GB = 1024 ** 3
BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1, "nf4": 0.5}

@dataclass
class Model:
    name: str; params: float; layers: int; hidden: int

# [listing: estimate]
def estimate(m, method="full", seq=2048, batch=1, checkpointing=True, lora_frac=0.005, optimiser=True):
    """Return a dict of GB per component for one GPU, no sharding."""
    if method == "full":
        w = m.params * BYTES["bf16"]; train = m.params; master = m.params * 4
    elif method == "lora":
        w = m.params * BYTES["bf16"]; train = m.params * lora_frac; master = train * 4
    elif method == "qlora":
        w = m.params * BYTES["nf4"] * 1.07; train = m.params * lora_frac; master = train * 4   # +7% quant constants
    else:
        raise ValueError(method)
    grads = train * BYTES["bf16"]
    opt = train * 8 if optimiser else 0
    act_per_layer = batch * seq * m.hidden * (2 if checkpointing else 34)            # bytes, bf16, rough
    act = act_per_layer * m.layers
    parts = dict(weights=w, grads=grads, optimiser=opt, master=master, activations=act)
    out = {k: v / GB for k, v in parts.items()}
    out["total"] = sum(out.values()) * 1.10                                              # 10% allocator/CUDA overhead
    return out
# [/listing]

MODELS = [Model("1B", 1.2e9, 16, 2048), Model("4B", 4.0e9, 36, 2560),
          Model("8B", 8.0e9, 36, 4096), Model("14B", 14.8e9, 40, 5120)]

def serving(m, dtype="bf16", ctx=8192, users=8, kv_heads=8, head_dim=128):
    """Weights plus KV cache: 2 (K and V) x layers x kv_heads x head_dim x ctx x users x bytes."""
    w = m.params * BYTES[dtype]
    kv = 2 * m.layers * kv_heads * head_dim * ctx * users * 2
    return {"weights": w / GB, "kv_cache": kv / GB, "total": (w + kv) / GB * 1.1}
