"""Chapter 5: train Wren on Juniper notes on a CPU, then check the KV cache."""
import time, torch
torch.set_num_threads(4)
from kiln.wren import Wren, WrenConfig, train, encode, decode
from kiln.corpus import train_val_ids
from kiln import ROOT, plots
from kiln.scoreboard import Scoreboard
tr, va = train_val_ids()
# [listing: train]
cfg = WrenConfig()                       # 4 layers, d=128, 4 query heads, 2 KV heads, ctx 128
model = Wren(cfg)
print("== wren ==")
print(f"parameters {model.n_params():,}  training bytes {len(tr):,}")
hist = train(model, tr, steps=800, bs=32, lr=3e-3, val_ids=va, log_every=200)
# [/listing]
torch.save({"cfg": cfg.__dict__, "state": model.state_dict()}, ROOT / "checkpoints" / "wren_ch05.pt")
Scoreboard().record(5, "wren_val_loss_bytes", round(hist[-1][2], 3), "nats/byte", "Wren 0.77M, 800 CPU steps")
# [listing: sample]
prompt = torch.tensor([encode("Mrs Patel called: 9yo Ragdoll cat, ")])
print("== sample ==")
print(repr(decode(model.generate(prompt, 70)[0].tolist())))
# [/listing]
# [listing: kvcache]
model.eval(); p = torch.tensor([encode("Pt: 12yo Labrador dog; ")])
t0 = time.time(); a = model.generate(p, 100, cache=True); t1 = time.time()
b = model.generate(p, 100, cache=False); t2 = time.time()
print("== kv-cache ==")
print(f"identical outputs: {torch.equal(a, b)}   with cache {t1-t0:.2f}s   without {t2-t1:.2f}s")
# [/listing]
f, ax = plots.fig()
ax.plot([h[0] for h in hist], [h[1] for h in hist], label="train", **plots.STYLES[0])
ax.plot([h[0] for h in hist], [h[2] for h in hist], label="validation", **plots.STYLES[1])
ax.set_xlabel("step"); ax.set_ylabel("cross-entropy (nats per byte)"); ax.legend(frameon=False)
print("figure", plots.save(f, 5, "wren_loss").name)
