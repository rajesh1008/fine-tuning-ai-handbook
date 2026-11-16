"""Rank sweep of from-scratch LoRA on Juno Scribe, plus a full-SFT and a PEFT reference at r=16."""
from common import *

print("== full-sft ==")
cached("full", lambda log: train_run(log, r=None, lr=LR_SFT))

print("== peft-r16 ==")
cached("peft_r16", lambda log: train_run(log, r=16, alpha=32, use_peft=True, lr=LR_LORA))

for r in (1, 2, 4, 8, 16, 32, 64):
    print(f"== rank-{r} ==")
    cached(f"rank_{r}", lambda log, r=r: train_run(log, r=r, alpha=2 * r, lr=LR_LORA))
