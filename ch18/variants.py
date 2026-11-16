"""LoRA+, PiSSA and VeRA on the same Scribe recipe as the rank-16 baseline."""
from common import *

print("== loraplus-16 ==")
cached("loraplus_16", lambda log: train_run(log, r=16, alpha=32, loraplus=16, lr=LR_LORA))

print("== loraplus-4 ==")
cached("loraplus_4", lambda log: train_run(log, r=16, alpha=32, loraplus=4, lr=LR_LORA))

print("== pissa ==")
cached("pissa", lambda log: train_run(log, r=16, alpha=32, init="pissa", lr=LR_LORA))

print("== vera ==")
cached("vera", lambda log: train_run(log, r=16, alpha=32, use_vera=True, lr=LR_LORA))
