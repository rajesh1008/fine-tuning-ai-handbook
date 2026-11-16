"""Try it yourself: LoRA at the full-FT learning rate and at ten times that rate;
weight decay 0.1; and two runs with the same seed plus one with a different seed.
"""
from common import *
from peft import LoraConfig

# [listing: lora]
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"])
# [/listing]

print("== lora-1e-3 ==")
cached("lora_1e-3", lambda log: run(log, lr=1e-3, peft_config=lora))
print("== lora-1e-2 ==")
cached("lora_1e-2", lambda log: run(log, lr=1e-2, peft_config=lora))
print("== lora-3e-3 ==")
cached("lora_3e-3", lambda log: run(log, lr=3e-3, peft_config=lora))

print("== wd-0.1 ==")
cached("wd_0.1", lambda log: run(log, lr=1e-3, wd=0.1))

print("== seed0-repeat ==")
# A second seed-0 run, stored under a different key, to measure residual non-determinism.
cached("seed0_repeat", lambda log: run(log, lr=1e-3, seed=0))
print("== seed1 ==")
cached("seed1", lambda log: run(log, lr=1e-3, seed=1))
