"""Chapter 4: one neuron by hand, a gradient check against PyTorch, then a tiny MLP trained with kiln.autograd."""
import random, math, torch
from kiln.autograd import Value, cross_entropy
# [listing: neuron]
w1, w2, b = Value(0.5), Value(-1.0), Value(0.1)
x1, x2 = 2.0, 1.0
z = w1 * x1 + w2 * x2 + b          # 0.5*2 - 1*1 + 0.1 = 0.1
y = z.tanh()
loss = (y - 1.0) ** 2
loss.backward()
print("== neuron ==")
print(f"z {z.data:.4f}  y {y.data:.4f}  loss {loss.data:.4f}")
print(f"dL/dw1 {w1.grad:.4f}  dL/dw2 {w2.grad:.4f}  dL/db {b.grad:.4f}")
# [/listing]
# [listing: check]
tw = torch.tensor([0.5, -1.0, 0.1], requires_grad=True)
ty = torch.tanh(tw[0] * x1 + tw[1] * x2 + tw[2])
((ty - 1.0) ** 2).backward()
print("== torch-check ==")
print("torch grads", [round(g, 4) for g in tw.grad.tolist()])
# [/listing]
# a two-layer network on a three-class toy problem: (temperature, heart-rate) -> triage
random.seed(0)
def sample():
    t, h = random.uniform(37.5, 40.5), random.uniform(60, 200)
    s = (t - 38.5) * 2 + (h - 120) / 30
    return [t - 38.5, (h - 120) / 40], 2 if s > 2 else 1 if s > 0 else 0
data = [sample() for _ in range(120)]
H = 8
W1 = [[Value(random.gauss(0, .5)) for _ in range(2)] for _ in range(H)]; B1 = [Value(0) for _ in range(H)]
W2 = [[Value(random.gauss(0, .5)) for _ in range(H)] for _ in range(3)]; B2 = [Value(0) for _ in range(3)]
params = [p for row in W1 + W2 for p in row] + B1 + B2
def forward(x):
    h = [(sum((w * xi for w, xi in zip(row, x)), Value(0)) + b).tanh() for row, b in zip(W1, B1)]
    return [sum((w * hi for w, hi in zip(row, h)), Value(0)) + b for row, b in zip(W2, B2)]
# [listing: train]
print("== mlp ==")
for epoch in range(30):
    loss = sum((cross_entropy(forward(x), y) for x, y in data), Value(0)) / len(data)
    for p in params: p.grad = 0.0
    loss.backward()
    for p in params: p.data -= 0.5 * p.grad
    if epoch % 10 == 9 or epoch == 0:
        acc = sum(max(range(3), key=lambda k: forward(x)[k].data) == y for x, y in data) / len(data)
        print(f"epoch {epoch+1:2d}  loss {loss.data:.3f}  accuracy {acc:.2f}  params {len(params)}")
# [/listing]
