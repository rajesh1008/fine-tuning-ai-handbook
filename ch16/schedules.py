"""Schedules at the same peak learning rate: cosine, linear, constant, and cosine with no warm-up."""
from common import *

# The 1e-3 cosine + warm-up run is the lr_1e-3 sweep entry; this file adds the rest.
print("== cosine-nowarm ==")
cached("cosine_nowarm", lambda log: run(log, lr=1e-3, sched="cosine", warmup=0))
print("== linear ==")
cached("linear", lambda log: run(log, lr=1e-3, sched="linear", warmup=6))
print("== constant ==")
cached("constant", lambda log: run(log, lr=1e-3, sched="constant", warmup=6))
print("== constant-nowarm ==")
cached("constant_nowarm", lambda log: run(log, lr=1e-3, sched="constant", warmup=0))
