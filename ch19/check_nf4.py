"""NF4 from scratch: codebook, round-trip error, double quant, bitsandbytes presence, QLoRA grads."""
import math, torch
from torch import nn
from kiln.peft.qlora import (
    NF4, INT4, QLoraLinear, quantize, dequantize, stored_bytes, rmse, codebook_tensor,
    PagedAdamW,
)
from common import *

print("== bnb-availability ==")
try:
    import bitsandbytes as bnb
    print(f"bitsandbytes {getattr(bnb, '__version__', '?')}  cuda {torch.cuda.is_available()}")
except Exception as e:
    print(f"bitsandbytes unavailable: {type(e).__name__}: {e}")
    print(f"torch {torch.__version__}  cuda {torch.cuda.is_available()}")
    print("NF4 is implemented from scratch in kiln.peft.qlora; no CUDA GPU on this box")

print("== codebook ==")
print("NF4", [round(v, 6) for v in NF4])
print("INT4", [round(v, 6) for v in INT4])
print(f"NF4 levels {len(NF4)}  includes zero {0.0 in NF4}  range {NF4[0]} to {NF4[-1]}")

print("== roundtrip ==")
torch.manual_seed(0)
# A normal matrix, the distribution NF4 was designed for, plus a real Pythia slice later.
W = torch.randn(128, 256)
rows = []
for kind in ("nf4", "int4"):
    for double in (False, True):
        packed, scales, scale2, n, n_scale, shape = quantize(W, kind=kind, double=double)
        rec = dequantize(packed, scales, scale2, n, shape, kind=kind, double=double)
        err = rmse(W, rec)
        mx = float((W - rec).abs().max())
        nbytes = stored_bytes(n, double=double)
        rows.append((kind, double, err, mx, nbytes))
        print(f"{kind} double={double}  rmse {err:.6f}  max_abs {mx:.6f}  bytes {nbytes}  fp32_bytes {n * 4}")

print("== double-quant-scale-error ==")
packed, scales, scale2, n, n_scale, shape = quantize(W, kind="nf4", double=True)
rec_ok = dequantize(packed, scales, scale2, n, shape, kind="nf4", double=True, broken=False)
rec_bad = dequantize(packed, scales, scale2, n, shape, kind="nf4", double=True, broken=True)
print(f"NF4+DQ rmse {rmse(W, rec_ok):.6f}")
print(f"broken DQ (int8 scales used raw) rmse {rmse(W, rec_bad):.6f}  max_abs {float((W-rec_bad).abs().max()):.3f}")

print("== block-size ==")
for block in (16, 64, 256, 1024):
    packed, scales, scale2, n, n_scale, shape = quantize(W, kind="nf4", block=block, double=True, dq_block=256)
    rec = dequantize(packed, scales, scale2, n, shape, kind="nf4", block=block, double=True, dq_block=256)
    print(f"block {block:4d}  rmse {rmse(W, rec):.6f}  stored_bytes {stored_bytes(n, block=block, double=True)}")

print("== qlora-layer ==")
# [listing: qlora-layer]
torch.manual_seed(0)
lin = nn.Linear(16, 8, bias=True)
ql = QLoraLinear(lin, r=2, alpha=4, kind="nf4", double=True)
x = torch.randn(5, 16)
y0 = lin(x)
yq = ql(x)
# [/listing]
print(f"untrained QLoRA vs dense (quant error only, B is zero) max_abs {float((y0-yq).abs().max()):.6f}")
Wrec = ql.dequant_weight()
print(f"weight rmse {rmse(lin.weight, Wrec):.6f}  stored {ql.stored_bytes()}  fp32 {lin.weight.numel()*4 + lin.bias.numel()*4}")

# Gradients should flow to A and B only, and match a dequantised LoRA path.
ql2 = QLoraLinear(lin, r=2, alpha=4, kind="nf4", double=True)
with torch.no_grad():
    ql2.A.copy_(ql.A)
    ql2.B.add_(0.1)   # make a nonzero residual so grads on A appear
Wdq = ql2.dequant_weight().detach()
ref = nn.Linear(16, 8, bias=True)
ref.weight.data.copy_(Wdq)
ref.bias.data.copy_(ql2.bias.data)
# reference residual
A = ql2.A.detach().clone().requires_grad_(True)
B = ql2.B.detach().clone().requires_grad_(True)
scale = ql2.scale
x2 = x.detach().clone().requires_grad_(True)
y_ref = nn.functional.linear(x2, Wdq, ref.bias) + scale * (x2 @ A.t() @ B.t())
loss_ref = y_ref.pow(2).mean()
loss_ref.backward()
x3 = x.detach().clone().requires_grad_(True)
y_q = ql2(x3)
loss_q = y_q.pow(2).mean()
loss_q.backward()
print("== qlora-grad ==")
print(f"forward vs dequant-LoRA max_abs {float((y_ref-y_q).abs().max()):.3e}")
print(f"grad A max_abs {float((A.grad - ql2.A.grad).abs().max()):.3e}")
print(f"grad B max_abs {float((B.grad - ql2.B.grad).abs().max()):.3e}")
print(f"grad x max_abs {float((x2.grad - x3.grad).abs().max()):.3e}")
print(f"qlora scale {ql2.scale:.6f}")

print("== pythia-slice ==")
model, tok = clone_base()
# Take one real QKV and one MLP weight from block 0.
qkv = model.gpt_neox.layers[0].attention.query_key_value.weight.detach()
mlp = model.gpt_neox.layers[0].mlp.dense_h_to_4h.weight.detach()
for name, W in (("qkv", qkv), ("mlp_up", mlp)):
    packed, scales, scale2, n, n_scale, shape = quantize(W, kind="nf4", double=True)
    rec = dequantize(packed, scales, scale2, n, shape, kind="nf4", double=True)
    packed_i, sc_i, s2_i, n_i, _, sh_i = quantize(W, kind="int4", double=True)
    rec_i = dequantize(packed_i, sc_i, s2_i, n_i, sh_i, kind="int4", double=True)
    print(f"{name} shape {tuple(W.shape)}  mean {float(W.mean()):.4f}  std {float(W.std()):.4f}  "
          f"nf4_rmse {rmse(W, rec):.6f}  int4_rmse {rmse(W, rec_i):.6f}")

print("== qlora-init-gap ==")
from kiln.peft import apply_qlora
probe = tok.apply_chat_template(scribe.messages(TEST[0], False),
                                add_generation_prompt=True, tokenize=False)
base_logits = logits_on(model, tok, probe)
n = apply_qlora(model, r=16, alpha=32, kind="nf4", double=True)
q_logits = logits_on(model, tok, probe)
gap = float((base_logits - q_logits).abs().max())
# How many greedy tokens of a 32-token continuation flip
def greedy(model, tok, text, n=32):
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    for _ in range(n):
        with torch.no_grad():
            nxt = model(ids).logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids[0]
# reload a clean base for a fair greedy compare
base2, _ = clone_base()
g_base = greedy(base2, tok, probe, 32)
g_q = greedy(model, tok, probe, 32)
plen = tok(probe, return_tensors="pt", add_special_tokens=False)["input_ids"].shape[1]
b_new, q_new = g_base[plen:], g_q[plen:]
L = min(len(b_new), len(q_new))
agree = int((b_new[:L] == q_new[:L]).sum())
diff = (b_new[:L] != q_new[:L]).nonzero()
first = int(diff[0]) if len(diff) else L
print(f"qlora wrapped {n}  init vs base max logit diff {gap:.3e}")
print(f"greedy 32-token agreement {agree}/{L}  first_diff_at {first}  prompt_len {plen}")
del model, base2

print("== paged-adamw ==")
p = nn.Parameter(torch.randn(32))
opt = PagedAdamW([p], lr=1e-2)
p.grad = torch.ones_like(p)
opt.step()
print(f"paged moment bytes {opt.page_bytes()}  param bytes {p.numel()*4}")
print(f"moment file dir has {len(opt._maps)} maps  step moved param rms {float(p.detach().pow(2).mean().sqrt()):.4f}")
