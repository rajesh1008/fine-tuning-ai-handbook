import torch
from kiln.wren import Wren, WrenConfig
print("== try1: parameter count as depth and width change ==")
for L, d in [(2, 128), (4, 128), (8, 128), (4, 256)]:
    print(L, d, f"{Wren(WrenConfig(n_layer=L, d=d)).n_params():,}")
print("== try2: RoPE makes q.k depend only on relative offset ==")
from kiln.wren import rope
q, k = torch.randn(1, 32), torch.randn(1, 32)
for a, b in [(3, 1), (10, 8), (100, 98)]:
    print(a, b, round((rope(q, torch.tensor([a])) @ rope(k, torch.tensor([b])).T).item(), 5))
print("== try3: why divide by sqrt(d) ==")
torch.manual_seed(0)
for d in (16, 64, 256):
    q, K = torch.randn(d), torch.randn(10, d)
    raw, scaled = (K @ q).softmax(0).max().item(), (K @ q / d ** 0.5).softmax(0).max().item()
    print(f"d={d:3d}  largest weight unscaled {raw:.3f}  scaled {scaled:.3f}")
