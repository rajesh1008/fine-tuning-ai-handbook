"""Try it yourself: a learning rate borrowed from large-model recipes, and loss on the whole sequence."""
from common import *
print("== try-lowlr =="); cached("try_lowlr", lambda log: run(log, n=512, learning_rate=5e-5))
print("== try-fullseq =="); cached("try_fullseq", lambda log: run(log, n=512, completion_only_loss=False))
