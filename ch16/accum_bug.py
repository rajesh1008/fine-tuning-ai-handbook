"""Gradient-accumulation loss normalisation: a token-level demo, then Scribe runs that keep
or drop the scale, plus a same-token comparison of one large batch against accumulated micros.
"""
from common import *
from kiln.train import hparams as hp

# [listing: math-demo]
print("== math ==")
def math_demo(log):
    # Two micro-batches of different length, with made-up per-token losses.
    short = torch.tensor([2.0, 2.0, 2.0, 2.0])            # 4 tokens
    long = torch.tensor([1.0] * 12)                         # 12 tokens
    token = float(torch.cat([short, long]).mean())          # token-weighted
    micro = float((short.mean() + long.mean()) / 2)         # equal weight per micro-batch
    none = float(short.mean() + long.mean())                # forgot to divide by accum
    logged_sum = float(short.sum() + long.sum())            # logging the sum, not the mean
    log(f"short_mean {float(short.mean()):.3f}  long_mean {float(long.mean()):.3f}")
    log(f"token_weighted {token:.3f}  micro_mean {micro:.3f}  no_divide {none:.3f}  logged_sum {logged_sum:.3f}")
    log(f"micro_minus_token {micro - token:.3f}  no_divide_over_token {none / token:.3f}")
    return {"token": token, "micro": micro, "none": none, "logged_sum": logged_sum}
cached("math", math_demo)
# [/listing]

# Token-weighted accumulation with 8 micro-batches of 1 should match a single batch of 8.
print("== accum-correct ==")
cached("accum_correct", lambda log: run(log, mb=1, accum=8, scale="token"))
print("== large-batch ==")
cached("large_batch", lambda log: run(log, mb=8, accum=1, scale="token"))

# The bug: the same 8-micro-batch window, but each micro-batch mean is backwarded unscaled.
print("== accum-bug ==")
cached("accum_bug", lambda log: run(log, mb=1, accum=8, scale="none"))

# The subtler bug: average the micro-batch means, equally, rather than all tokens.
print("== accum-micro ==")
cached("accum_micro", lambda log: run(log, mb=1, accum=8, scale="micro"))
