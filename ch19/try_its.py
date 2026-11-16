"""Try it yourself: uniform INT4 instead of NF4, and NF4 without double quantisation."""
from common import *

print("== qlora-int4 ==")
cached("qlora_int4", lambda log: train_run(log, kind="qlora", qkind="int4", double=True))

print("== qlora-no-dq ==")
cached("qlora_nodq", lambda log: train_run(log, kind="qlora", qkind="nf4", double=False))
