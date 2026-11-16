"""Deliberate failure: initialise B with Kaiming noise instead of zeros.

The untrained adapter then no longer equals the base model, which the merge-gap
and init-vs-base checks in train_run will report, and the trained Scribe score
is the number the chapter quotes.
"""
from common import *

print("== inject-nonzero-B ==")
cached("inject", lambda log: train_run(log, r=16, alpha=32, init="nonzero_B", lr=LR_LORA))
