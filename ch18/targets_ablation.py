"""Attention-only LoRA against all-linear LoRA, including a parameter-matched higher-rank attention run."""
from common import *

print("== attn-r16 ==")
cached("attn_r16", lambda log: train_run(log, r=16, alpha=32, targets=ATTENTION, lr=LR_LORA))

# all-linear r=16 has 6 * 16 * 2048 = 196,608 params.
# attention-only has 6 * r * 768 = 4,608 r, so r=43 is 198,144, the closest match.
print("== attn-r43 ==")
cached("attn_r43", lambda log: train_run(log, r=43, alpha=86, targets=ATTENTION, lr=LR_LORA))
