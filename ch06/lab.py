"""Chapter 6 lab: brief fine-tune of the extended Wren; does the initialisation still matter after 150 steps?"""
import torch, re, sys, torch.nn.functional as F
torch.set_num_threads(4)
sys.path.insert(0, "ch06")
from add_tokens_safely import extended, enc, texts, bits_per_byte
from kiln.wren import batches
from kiln.juniper import make_notes
train_ids = []
for r in make_notes(4000, seed=31): train_ids += enc(r["text"] + "\n")
# [listing: tune]
print("== tune ==")
for init in ("mean of pieces", "default N(0,1)"):
    torch.manual_seed(0); m = extended(init).train(); g = torch.Generator().manual_seed(0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for step in range(150):
        x, y = batches(train_ids, 128, 16, g)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward(); opt.step()
    print(f"{init:16s} after 150 steps: bits/byte {bits_per_byte(m.eval(), texts):.3f}")
# [/listing]
