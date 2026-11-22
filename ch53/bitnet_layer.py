"""BitNet-style ternary linear layers in Python, trained on a tiny Wren.

The absmean map snaps every weight to {-1, 0, +1} times a scale. A straight-
through estimator lets the real-valued shadow weights receive gradients. This
is a from-scratch teaching layer, not the packed kernel that Microsoft ships
with bitnet.cpp.
"""
import copy, time, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import *
from kiln.wren import Wren, WrenConfig, encode, train as wren_train, evaluate as wren_eval


class BitLinear(nn.Module):
    """A linear map whose weights are ternary at every forward pass."""

    def __init__(self, in_f, out_f, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    # [listing: bit-linear]
    def quant_weight(self):
        scale = self.weight.abs().mean().clamp(min=1e-5)
        q = (self.weight / scale).round().clamp(-1, 1)
        return q, scale

    def forward(self, x):
        q, scale = self.quant_weight()
        w = self.weight + (q * scale - self.weight).detach()
        return F.linear(x, w, self.bias)
    # [/listing]


def swap_bitlinear(model):
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        bit = BitLinear(mod.in_features, mod.out_features, bias=mod.bias is not None)
        with torch.no_grad():
            bit.weight.copy_(mod.weight.data)
            if mod.bias is not None:
                bit.bias.copy_(mod.bias.data)
        parent, attr = _parent(model, name)
        setattr(parent, attr, bit) if not attr.isdigit() else parent.__setitem__(int(attr), bit)
        n += 1
    return n


def _parent(model, dotted):
    parts = dotted.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent, parts[-1]


def corpus():
    train, test = scribe.splits()
    # Byte-level SOAP records, plus the raw dictations, so Wren has something to model.
    tr = "\n".join(e["record"] + "\n" + e["dictation"] for e in train)
    te = "\n".join(e["record"] + "\n" + e["dictation"] for e in test)
    return encode(tr), encode(te), len(tr), len(te)


def run_train(log):
    ids_tr, ids_te, ntr, nte = corpus()
    log("== bitnet-corpus ==")
    log(f"train_chars {ntr}  test_chars {nte}  train_bytes {len(ids_tr)}  test_bytes {len(ids_te)}")
    cfg = WrenConfig(vocab=256, ctx=64, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.0)
    steps, bs, lr = 300, 32, 3e-3
    torch.manual_seed(0)
    fp = Wren(cfg)
    log(f"wren params {fp.n_params()}  d {cfg.d}  layers {cfg.n_layer}  ctx {cfg.ctx}")
    log("== train-fp32 ==")
    hist_fp = wren_train(fp, ids_tr, steps=steps, bs=bs, lr=lr, seed=0, log_every=50,
                         val_ids=ids_te, log=lambda s: log("fp32 " + s))
    val_fp = wren_eval(fp, ids_te)
    log(f"fp32 final_val {val_fp:.4f}  last_train {hist_fp[-1][1]:.4f}")

    torch.manual_seed(0)
    bit = Wren(cfg)
    nswap = swap_bitlinear(bit)
    # How ternary is a freshly initialised network?
    n_zero = n_pm = n_all = 0
    for m in bit.modules():
        if isinstance(m, BitLinear):
            q, scale = m.quant_weight()
            n_zero += int((q == 0).sum())
            n_pm += int((q != 0).sum())
            n_all += q.numel()
            first_scale = float(scale)
    log("== train-bitnet ==")
    log(f"swapped {nswap}  init_zero_frac {n_zero / n_all:.4f}  init_scale {first_scale:.5f}")
    hist_b = wren_train(bit, ids_tr, steps=steps, bs=bs, lr=lr, seed=0, log_every=50,
                        val_ids=ids_te, log=lambda s: log("bit  " + s))
    val_b = wren_eval(bit, ids_te)
    n_zero = n_pm = n_all = 0
    scales = []
    for m in bit.modules():
        if isinstance(m, BitLinear):
            q, scale = m.quant_weight()
            n_zero += int((q == 0).sum())
            n_pm += int((q != 0).sum())
            n_all += q.numel()
            scales.append(float(scale))
    log(f"bit final_val {val_b:.4f}  last_train {hist_b[-1][1]:.4f}  "
        f"zero_frac {n_zero / n_all:.4f}  mean_scale {sum(scales)/len(scales):.5f}")

    # Post-hoc absmean snap of the trained fp32 Wren: a 1.58-bit PTQ, not a native model.
    snapped = copy.deepcopy(fp)
    nswap2 = swap_bitlinear(snapped)
    val_ptq = wren_eval(snapped, ids_te)
    log("== bitnet-ptq ==")
    log(f"swapped {nswap2}  ptq_val {val_ptq:.4f}  fp32_val {val_fp:.4f}  native_val {val_b:.4f}")
    return dict(train_chars=ntr, test_chars=nte, params=fp.n_params(), steps=steps,
                fp32_val=val_fp, fp32_hist=hist_fp, bit_val=val_b, bit_hist=hist_b,
                ptq_val=val_ptq, zero_frac=n_zero / n_all, nswap=nswap,
                mean_scale=sum(scales) / len(scales))


def main():
    return cached("bitnet", run_train)


if __name__ == "__main__":
    main()
