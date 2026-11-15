"""Failure injection: two classic training-loop bugs on the same problem."""
import torch
torch.manual_seed(0)
X = torch.randn(512, 20) * torch.logspace(-1, 1, 20); y = X @ torch.randn(20)
def run(lr, zero_grad=True, steps=60):
    w = torch.zeros(20, requires_grad=True); opt = torch.optim.SGD([w], lr=lr)
    for s in range(steps):
        loss = ((X @ w - y) ** 2).mean()
        if zero_grad: opt.zero_grad()
        loss.backward(); opt.step()
    return loss.item()
# [listing: inject]
print("== inject ==")
print(f"healthy        lr=0.004          final loss {run(0.004):.4g}")
print(f"learning rate  lr=0.05 (12.5x)   final loss {run(0.05):.4g}")
print(f"no zero_grad   lr=0.004          final loss {run(0.004, zero_grad=False):.4g}")
# [/listing]
