"""Derive LoRA on a matrix you can print, then check kiln.peft against PEFT and the merge identity."""
import math, torch
from torch import nn
from peft import LoraConfig, get_peft_model
from kiln.peft.lora_from_scratch import LoraLinear, scaling
from common import *

print("== toy-matrix ==")
# [listing: toy]
W = torch.tensor([[4.0, 1.0, 0.0, 2.0],
                  [1.0, 3.0, 1.0, 0.0],
                  [0.0, 1.0, 2.0, 1.0]])
U, S, Vh = torch.linalg.svd(W, full_matrices=False)
A = (torch.sqrt(S[:2])[:, None] * Vh[:2, :])
B = U[:, :2] * torch.sqrt(S[:2])
recon = B @ A
# [/listing]
print("W")
print(W)
print("singular values", [round(float(s), 4) for s in S])
print("rank-2 reconstruction error", float((W - recon).norm()).__round__(4))
print("rank-1 reconstruction error", float((W - torch.outer(U[:, 0] * S[0], Vh[0])).norm()).__round__(4))

print("== peft-match ==")
torch.manual_seed(0)
base = nn.Linear(8, 6, bias=True)
# a detached clone for PEFT to own
other = nn.Linear(8, 6, bias=True)
other.weight.data.copy_(base.weight.data)
other.bias.data.copy_(base.bias.data)
ours = LoraLinear(base, r=3, alpha=6, scale="lora", init="lora")
# wrap the clone with PEFT by putting it in a tiny module
class Wrap(nn.Module):
    def __init__(self, lin):
        super().__init__(); self.proj = lin
    def forward(self, x):
        return self.proj(x)
wrapped = Wrap(other)
cfg = LoraConfig(r=3, lora_alpha=6, lora_dropout=0.0, target_modules=["proj"],
                 bias="none", init_lora_weights=True)
peft_m = get_peft_model(wrapped, cfg)
# copy A, B from ours into PEFT so the adapters are identical
layer = peft_m.proj
layer.lora_A["default"].weight.data.copy_(ours.A.data)
layer.lora_B["default"].weight.data.copy_(ours.B.data)
x = torch.randn(4, 8)
y_ours = ours(x)
y_peft = peft_m(x)
fwd = float((y_ours - y_peft).abs().max())
print(f"forward max abs diff {fwd:.3e}")
# gradients
loss_o = y_ours.pow(2).mean(); loss_o.backward()
loss_p = y_peft.pow(2).mean(); loss_p.backward()
gA = float((ours.A.grad - layer.lora_A["default"].weight.grad).abs().max())
gB = float((ours.B.grad - layer.lora_B["default"].weight.grad).abs().max())
print(f"grad A max abs diff {gA:.3e}")
print(f"grad B max abs diff {gB:.3e}")
print(f"ours scale {ours.scale:.6f}  peft scale {float(layer.scaling['default']):.6f}")
print(f"scaling(6,3,lora) {scaling(6,3,'lora'):.6f}  rslora {scaling(6,3,'rslora'):.6f}")

print("== merge-identity ==")
ours.zero_grad(); layer.lora_A["default"].weight.grad = None; layer.lora_B["default"].weight.grad = None
# nudge the adapter so the residual is non-zero
with torch.no_grad():
    ours.B.add_(0.1)
    layer.lora_B["default"].weight.add_(0.1)
y_before = ours(x).detach()
ours.merge()
y_merged = ours(x).detach()
gap = float((y_before - y_merged).abs().max())
print(f"from-scratch merge max abs diff {gap:.3e}")
ours.unmerge()
y_back = ours(x).detach()
print(f"unmerge restores forward {float((y_before - y_back).abs().max()):.3e}")

print("== zero-B-init ==")
torch.manual_seed(1)
lin = nn.Linear(8, 6, bias=True)
ref = nn.Linear(8, 6, bias=True)
ref.weight.data.copy_(lin.weight.data); ref.bias.data.copy_(lin.bias.data)
good = LoraLinear(lin, r=3, alpha=6, init="lora")
x = torch.randn(4, 8)
print(f"zero-B vs base max abs {float((good(x) - ref(x)).abs().max()):.3e}")
# same layer, bad init on a copy of the same W
lin2 = nn.Linear(8, 6, bias=True)
lin2.weight.data.copy_(ref.weight.data); lin2.bias.data.copy_(ref.bias.data)
torch.manual_seed(1)
bad = LoraLinear(lin2, r=3, alpha=6, init="nonzero_B")
print(f"nonzero-B vs base max abs {float((bad(x) - ref(x)).abs().max()):.3e}")

print("== pissa-init ==")
torch.manual_seed(2)
lin = nn.Linear(8, 6, bias=True)
ref = nn.Linear(8, 6, bias=True)
ref.weight.data.copy_(lin.weight.data); ref.bias.data.copy_(lin.bias.data)
pissa = LoraLinear(lin, r=3, alpha=6, init="pissa")
print(f"PiSSA at init vs base max abs {float((pissa(x) - ref(x)).abs().max()):.3e}")
print(f"PiSSA residual frobenius / original {(lin.weight - ref.weight).norm() / ref.weight.norm():.4f}")
