"""Activation-aware weight quantisation (AWQ) and SmoothQuant, from scratch.

AWQ searches a per-input-channel scale that protects the weight entries that
see large activations, then integer-quantises the rescaled weight. SmoothQuant
moves the same kind of outlier from activations onto the weights with a closed
form, so that a later int8 activation quantiser sees a smoother tensor.
"""
import torch
import torch.nn as nn
from .int8_from_scratch import roundtrip_int


@torch.no_grad()
def collect_act_scales(model, batches, pred=None):
    """Mean absolute activation per input channel, for every nn.Linear."""
    hooks, acc, count = [], {}, {}

    def make(name):
        def hook(_m, inp, _out):
            x = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
            s = x.abs().mean(0)
            if name not in acc:
                acc[name] = s; count[name] = x.shape[0]
            else:
                n0, n1 = count[name], x.shape[0]
                acc[name] = (acc[name] * n0 + s * n1) / (n0 + n1)
                count[name] = n0 + n1
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (pred is None or pred(name, mod)):
            hooks.append(mod.register_forward_hook(make(name)))
    model.eval()
    for ids in batches:
        _ = model(ids)
    for h in hooks:
        h.remove()
    return acc


# [listing: awq-search]
@torch.no_grad()
def awq_linear(W, act_scale, bits=4, group=128, ngrid=20, symmetric=True):
    """Search a scale s = a^ratio that minimises activation-weighted RTN error."""
    W = W.detach().to(torch.float32)
    a = act_scale.to(W.device, torch.float32).clamp(min=1e-6)
    a = a / a.amax().clamp(min=1e-6)
    best, best_err = None, None
    for i in range(ngrid + 1):
        s = a.pow(i / ngrid).clamp(min=1e-3)
        rec, _ = roundtrip_int(W * s, bits=bits, symmetric=symmetric, axis=1, group=group)
        rec = rec / s
        err = ((W - rec) * a).pow(2).mean()
        if best_err is None or err < best_err:
            best, best_err = rec, err
    return best, float(best_err)
# [/listing]


@torch.no_grad()
def awq_model(model, act_scales, bits=4, group=128, ngrid=20, skip=None, symmetric=True):
    skip = skip or ()
    n, errs = 0, []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name not in act_scales:
            continue
        if any(s in name for s in skip):
            continue
        rec, err = awq_linear(mod.weight.data, act_scales[name], bits=bits,
                              group=group, ngrid=ngrid, symmetric=symmetric)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
        n += 1
        errs.append(err)
    return n, (sum(errs) / len(errs) if errs else 0.0)


# [listing: smoothquant]
@torch.no_grad()
def smooth_scales(W, act_max, alpha=0.5):
    """Per-input-channel migration s_j = max(|X_j|)^α / max(|W_j|)^{1-α}."""
    w_max = W.detach().to(torch.float32).abs().amax(0).clamp(min=1e-8)
    a = act_max.to(W.device, torch.float32).clamp(min=1e-8)
    return a.pow(alpha) / w_max.pow(1.0 - alpha)
# [/listing]


class SmoothLinear(nn.Module):
    """A Linear whose incoming activations are divided by s, with W already times s."""

    def __init__(self, linear, s, bits_w=8, bits_a=8, quant_act=True):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        self.register_buffer("s", s.detach().to(self.weight.dtype))
        self.bits_w, self.bits_a, self.quant_act = bits_w, bits_a, quant_act

    def forward(self, x):
        x = x / self.s
        if self.quant_act:
            rec, _ = roundtrip_int(x, bits=self.bits_a, symmetric=True, axis=-1, group=x.shape[-1])
            x = rec.to(x.dtype)
        W, _ = roundtrip_int(self.weight, bits=self.bits_w, symmetric=True, axis=0)
        return nn.functional.linear(x, W.to(self.weight.dtype), self.bias)


def apply_smoothquant(model, act_maxes, alpha=0.5, bits_w=8, bits_a=8, skip=None, quant_act=True):
    skip = skip or ()
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or name not in act_maxes:
            continue
        if any(s in name for s in skip):
            continue
        s = smooth_scales(mod.weight.data, act_maxes[name], alpha=alpha)
        W = mod.weight.data.float() * s
        lin = nn.Linear(mod.in_features, mod.out_features, bias=mod.bias is not None)
        lin.weight.data.copy_(W.to(mod.weight.dtype))
        if mod.bias is not None:
            lin.bias.data.copy_(mod.bias.data)
        wrapped = SmoothLinear(lin, s, bits_w=bits_w, bits_a=bits_a, quant_act=quant_act)
        _swap(model, name, wrapped)
        n += 1
    return n


def _swap(model, dotted, new):
    parts = dotted.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p) if not p.isdigit() else parent[int(p)]
    name = parts[-1]
    if name.isdigit():
        parent[int(name)] = new
    else:
        setattr(parent, name, new)


@torch.no_grad()
def collect_act_maxes(model, batches, pred=None):
    """Per-channel max-abs of Linear inputs, used by SmoothQuant."""
    hooks, acc = [], {}

    def make(name):
        def hook(_m, inp, _out):
            x = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
            m = x.abs().amax(0)
            acc[name] = m if name not in acc else torch.maximum(acc[name], m)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (pred is None or pred(name, mod)):
            hooks.append(mod.register_forward_hook(make(name)))
    model.eval()
    for ids in batches:
        _ = model(ids)
    for h in hooks:
        h.remove()
    return acc
