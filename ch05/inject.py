"""Failure injection: remove the causal mask and train. The loss looks wonderful."""
import torch
torch.set_num_threads(4)
from kiln.wren import Wren, WrenConfig, train, evaluate, encode, decode
from kiln.corpus import train_val_ids
tr, va = train_val_ids(4000)
print("== inject ==")
for causal in (True, False):
    torch.manual_seed(0)
    # [listing: inject]
    m = Wren(WrenConfig(causal=causal))
    train(m, tr, steps=200, bs=32, lr=3e-3, log_every=200, log=lambda s: None)
    # [/listing]
    gen = m.generate(torch.tensor([encode("Pt: 5yo dog; ")]), 40, cache=False)
    m.c.causal = True; honest = evaluate(m, va); m.c.causal = causal
    print(f"causal={causal!s:5s} train-mode val loss {evaluate(m, va):.3f}   loss with mask restored {honest:.3f}")
    print(f"   sample: {decode(gen[0].tolist())!r}")
