"""Injected failure: the end-of-turn token is stripped from every training completion."""
from common import *
# [listing: no-eos]
print("== inject =="); cached("inject", lambda log: run(log, n=512, keep_eos=False))   # the bug
# [/listing]
