"""Alpha and rsLoRA scaling comparisons at rank 16, all-linear targets."""
from common import *

# default in the rank sweep is r=16, alpha=32, scale=lora (alpha/r = 2)
for alpha in (8, 16, 64):
    print(f"== alpha-{alpha} ==")
    cached(f"alpha_{alpha}", lambda log, a=alpha: train_run(log, r=16, alpha=a, scale="lora", lr=LR_LORA))

# same alpha=32, but divide by sqrt(r) instead of r (scale = 8, four times the default)
print("== rslora-a32 ==")
cached("rslora_a32", lambda log: train_run(log, r=16, alpha=32, scale="rslora", lr=LR_LORA))

# match the default effective scale of 2: alpha / sqrt(16) = 2 => alpha = 8
print("== rslora-a8 ==")
cached("rslora_a8", lambda log: train_run(log, r=16, alpha=8, scale="rslora", lr=LR_LORA))
