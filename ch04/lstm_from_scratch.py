"""Chapter 4: an LSTM cell written out, and the vanishing gradient across 50 steps (RNN versus LSTM)."""
import torch, torch.nn as nn
from kiln import plots
torch.manual_seed(0)
# [listing: cell]
class LSTMCell(nn.Module):
    def __init__(self, n_in, n_h):
        super().__init__(); self.lin = nn.Linear(n_in + n_h, 4 * n_h)
        with torch.no_grad(): self.lin.bias[n_h:2 * n_h] = 1.0       # forget-gate bias starts at 1
    def forward(self, x, h, c):
        i, f, g, o = self.lin(torch.cat([x, h], -1)).chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)    # additive memory path
        return torch.sigmoid(o) * torch.tanh(c), c
# [/listing]
class RNNCell(nn.Module):
    def __init__(self, n_in, n_h): super().__init__(); self.lin = nn.Linear(n_in + n_h, n_h)
    def forward(self, x, h, c): return torch.tanh(self.lin(torch.cat([x, h], -1))), c
# [listing: vanish]
def grad_profile(cell, T=50, n_h=32):
    xs = [torch.randn(1, 8, requires_grad=True) for _ in range(T)]
    h = c = torch.zeros(1, n_h)
    for x in xs: h, c = cell(x, h, c)
    h.sum().backward()                                   # loss depends on the last state only
    return [x.grad.norm().item() for x in xs]           # how much each earlier input still matters
rnn, lstm = grad_profile(RNNCell(8, 32)), grad_profile(LSTMCell(8, 32))
print("== vanish ==")
for t in (49, 40, 25, 10, 0):
    print(f"input at step {t:2d}: |grad| RNN {rnn[t]:.2e}   LSTM {lstm[t]:.2e}")
# [/listing]
f, ax = plots.fig()
ax.plot(range(50), rnn, label="plain RNN", **{**plots.STYLES[0], "marker": None})
ax.plot(range(50), lstm, label="LSTM (forget bias 1)", **{**plots.STYLES[1], "marker": None})
ax.set_yscale("log"); ax.set_xlabel("input position (49 = most recent)"); ax.set_ylabel("gradient norm reaching the input (log)")
ax.legend(frameon=False)
print("figure", plots.save(f, 4, "vanishing").name)
