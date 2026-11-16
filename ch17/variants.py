"""LoRA and top-two-block fine-tunes, for the layer-delta and plasticity-stability comparisons."""
from common import *
from peft import LoraConfig

print("== lora ==")
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"])
cached("lora", lambda log: train_and_measure(log, lr=3e-3, peft_config=lora))

print("== top2 ==")
cached("top2", lambda log: train_and_measure(log, lr=LR, freeze_k=2))
