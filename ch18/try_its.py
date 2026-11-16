"""Two variations: forget the 1/r in the scaling, and a 10x-smaller LoRA learning rate."""
from common import *

print("== wrong-scale ==")
# scaling kind "none" uses alpha itself (32), sixteen times the default alpha/r = 2
cached("wrong_scale", lambda log: train_run(log, r=16, alpha=32, scale="none", lr=LR_LORA))

print("== lora-lr-sft ==")
# use the full-SFT learning rate of 3e-4 on LoRA, against the 10x default
cached("lora_lr_sft", lambda log: train_run(log, r=16, alpha=32, lr=LR_SFT))
