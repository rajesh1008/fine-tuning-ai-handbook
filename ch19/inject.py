"""Deliberate failure: QLoRA with broken double-quant dequantisation."""
from common import *

print("== inject-broken-dq ==")
cached("inject", lambda log: train_run(log, kind="qlora", broken=True, double=True))
