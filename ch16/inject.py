"""Injected failure: early stopping on training loss at 0.30, a threshold the format
reaches before the house rules do.
"""
from common import *
from kiln.train import hparams as hp

# [listing: inject]
print("== inject ==")
cached("inject", lambda log: run(log, early=hp.EarlyStop(0.30), curve=10))
# [/listing]
