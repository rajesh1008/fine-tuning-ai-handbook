"""Chapter 4: SGD, momentum and AdamW on the same badly-scaled problem, and a warm-up/cosine schedule."""
import torch
from kiln import plots
torch.manual_seed(0)
X = torch.randn(512, 20) * torch.logspace(-1, 1, 20)       # features on scales from 0.1 to 10
w_true = torch.randn(20); y = X @ w_true + 0.1 * torch.randn(512)
def run(make, steps=200):
    w = torch.zeros(20, requires_grad=True); opt = make([w]); hist = []
    for _ in range(steps):
        loss = ((X @ w - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); hist.append(loss.item())
    return hist
# [listing: compare]
runs = {"SGD lr=0.004": lambda p: torch.optim.SGD(p, lr=0.004),
        "SGD+momentum 0.9": lambda p: torch.optim.SGD(p, lr=0.004, momentum=0.9),
        "AdamW lr=0.1": lambda p: torch.optim.AdamW(p, lr=0.1, weight_decay=0.0)}
print("== optimisers ==")
curves = {k: run(m) for k, m in runs.items()}
for k, h in curves.items(): print(f"{k:18s} loss@10 {h[9]:9.3f}  loss@200 {h[-1]:8.4f}")
# [/listing]
f, ax = plots.fig()
for i, (k, h) in enumerate(curves.items()):
    ax.plot(h, label=k, color=plots.STYLES[i]["color"], ls=plots.STYLES[i]["ls"])
ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("training loss (log)"); ax.legend(frameon=False)
print("figure", plots.save(f, 4, "optimisers").name)
