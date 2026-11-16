"""AdamW, a CPU 8-bit AdamW, and Muon (hidden weights) plus AdamW (the rest), same schedule."""
from common import *
from kiln.train import hparams as hp
from kiln.train import sft

# The AdamW arm is the lr_1e-3 sweep entry. This file adds the other two optimisers
# and a one-step state-size comparison at initialisation.

print("== opt-memory ==")
def opt_memory(log):
    out = {}
    for name in ("adamw", "adamw8bit", "muon"):
        model, tok = sft.load(BASE)
        n = sum(p.numel() for p in model.parameters())
        out["params"] = n
        opt = hp.make_optim(model, name, lr=LR, wd=0.0)
        loss = sum(p.sum() * 0 for p in model.parameters() if p.requires_grad)
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        b = hp.state_bytes(opt)
        out[name] = b
        extra = ""
        if name == "muon":
            muon, other = hp.split_muon(model)
            extra = (f"  muon_tensors {len(muon)}  adamw_tensors {len(other)}  "
                     f"muon_params {sum(p.numel() for p in muon):,}  "
                     f"adamw_params {sum(p.numel() for p in other):,}")
        log(f"{name}  state {b:,} bytes  bytes_per_param {b / n:.2f}{extra}")
        del opt, model
    return out
cached("opt_memory", opt_memory)

print("== adamw8bit ==")
cached("adamw8bit", lambda log: run(log, optim="adamw8bit"))
print("== muon ==")
cached("muon", lambda log: run(log, optim="muon"))
