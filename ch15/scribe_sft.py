"""Juno Scribe SFT with TRL: full fine-tuning with a learning curve, then partial freezing and LoRA."""
from common import *
from peft import LoraConfig

print("== full =="); cached("full", lambda log: run(log, n=512, mode="full", curve=10))
print("== top2 =="); cached("top2", lambda log: run(log, n=512, mode="top2"))
# [listing: lora]
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"])
# [/listing]
print("== lora =="); cached("lora", lambda log: run(log, n=512, peft_config=lora))
print("== small =="); cached("small", lambda log: run(log, n=64, mode="full"))
