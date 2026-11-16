"""QLoRA bake-off: LoRA, QLoRA, DoRA, QDoRA, prompt/prefix tuning, IA3, LISA, GaLore, Spectrum."""
from common import *

ORDER = [
    ("full",      dict(kind="full")),
    ("lora",      dict(kind="lora")),
    ("qlora",     dict(kind="qlora")),
    ("dora",      dict(kind="dora")),
    ("qdora",     dict(kind="qdora")),
    ("ia3",       dict(kind="ia3")),
    ("prompt",    dict(kind="prompt", prompt_tokens=16)),
    ("prefix",    dict(kind="prefix", prefix_len=16)),
    ("lisa",      dict(kind="lisa", lisa_k=2)),
    ("spectrum",  dict(kind="spectrum", spectrum_k=3)),
    ("galore",    dict(kind="galore", galore_rank=32)),
]

for key, kw in ORDER:
    print(f"== {key} ==")
    cached(key, lambda log, kw=kw: train_run(log, **kw))
