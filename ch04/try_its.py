import torch
print("== try1: forget-gate bias 0 versus 1 (gradient at step 0 after 50 steps) ==")
import importlib.util, sys
sys.argv = ["x"]
from torch import nn
torch.manual_seed(0)
for fb in (0.0, 1.0, 3.0):
    lin = nn.Linear(40, 128)
    with torch.no_grad(): lin.bias[32:64] = fb
    xs = [torch.randn(1, 8, requires_grad=True) for _ in range(50)]; h = c = torch.zeros(1, 32)
    for x in xs:
        i, f, g, o = lin(torch.cat([x, h], -1)).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g); h = torch.sigmoid(o) * torch.tanh(c)
    h.sum().backward(); print(f"forget bias {fb}: |grad step 0| {xs[0].grad.norm():.2e}")
print("== try2: AdamW learning rates ==")
X = torch.randn(512, 20) * torch.logspace(-1, 1, 20); y = X @ torch.randn(20)
for lr in (0.01, 0.1, 1.0):
    w = torch.zeros(20, requires_grad=True); o = torch.optim.AdamW([w], lr=lr, weight_decay=0)
    for _ in range(200): l = ((X @ w - y) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    print(lr, round(l.item(), 4))
print("== try3: gradient clipping at 1.0 with lr=0.05 SGD ==")
w = torch.zeros(20, requires_grad=True); o = torch.optim.SGD([w], lr=0.05)
for _ in range(60):
    l = ((X @ w - y) ** 2).mean(); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_([w], 1.0); o.step()
print(round(l.item(), 4))
