"""Low-rank adaptation implemented from first principles, for Chapter 18.

A LoraLinear is a frozen nn.Linear plus two thin factors A (r x in) and B (out x r).
The forward pass is y = x W^T + b + scale * (x A^T) B^T, which matches PEFT's layout
so a copied adapter agrees to numerical precision. Merge writes scale * B @ A into W
and then the adapter path is skipped, so inference costs the same as the base layer.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import hashlib, math, torch
from torch import nn

ALL_LINEAR = ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
ATTENTION = ["query_key_value", "dense"]


# [listing: scaling]
def scaling(alpha, r, kind="lora"):
    """Return the multiplier in front of BA. Standard LoRA uses alpha/r; rsLoRA uses alpha/sqrt(r)."""
    if kind in ("lora", "standard"):
        return alpha / r
    if kind in ("rslora", "rs"):
        return alpha / math.sqrt(r)
    if kind == "none":
        return float(alpha)          # injected failure: forget to divide by r
    raise ValueError(kind)
# [/listing]


class LoraLinear(nn.Module):
    """Frozen linear layer plus a low-rank residual scale * B @ A."""

    def __init__(self, base: nn.Linear, r, alpha=None, dropout=0.0, scale="lora",
                 init="lora"):
        super().__init__()
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {r}")
        self.r = r
        self.alpha = float(r if alpha is None else alpha)
        self.scale = scaling(self.alpha, r, scale)
        self.merged = False
        # [listing: factors]
        self.weight = base.weight
        self.weight.requires_grad = False
        self.bias = base.bias
        if self.bias is not None:
            self.bias.requires_grad = False
        out, inn = base.weight.shape
        self.A = nn.Parameter(torch.empty(r, inn, dtype=base.weight.dtype))
        self.B = nn.Parameter(torch.empty(out, r, dtype=base.weight.dtype))
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()
        self.reset_parameters(init)
        # [/listing]

    def reset_parameters(self, init="lora"):
        if init == "lora":
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            nn.init.zeros_(self.B)
        elif init == "nonzero_B":
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        elif init == "pissa":
            self._init_pissa()
        else:
            raise ValueError(init)

    def _init_pissa(self):
        """Principal-component init: BA carries the top-r slice of W, the residual stays frozen."""
        W = self.weight.data.float()
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        r = min(self.r, S.numel())
        s = torch.sqrt(S[:r] / self.scale)
        self.A.data.zero_()
        self.B.data.zero_()
        self.A.data[:r].copy_((s[:, None] * Vh[:r, :]).to(self.A.dtype))
        self.B.data[:, :r].copy_((U[:, :r] * s).to(self.B.dtype))
        self.weight.data -= (self.scale * (self.B @ self.A)).to(self.weight.dtype)

    # [listing: forward]
    def forward(self, x):
        y = nn.functional.linear(x, self.weight, self.bias)
        if self.merged:
            return y
        z = self.drop(x)
        return y + (z @ self.A.t() @ self.B.t()) * self.scale
    # [/listing]

    def delta(self):
        return self.scale * (self.B @ self.A)

    def merge(self):
        if not self.merged:
            self.weight.data += self.delta()
            self.merged = True
        return self

    def unmerge(self):
        if self.merged:
            self.weight.data -= self.delta()
            self.merged = False
        return self


class VeraBank(nn.Module):
    """One frozen random (A, B) pair per unique (out, in, r) shape, shared across layers."""

    def __init__(self):
        super().__init__()
        self._keys = {}

    def pair(self, out, inn, r, dtype, device, key=None):
        key = key or f"{out}_{inn}_{r}"
        if key not in self._keys:
            seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                A = torch.empty(r, inn, dtype=torch.float32)
                B = torch.empty(out, r, dtype=torch.float32)
                nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                nn.init.kaiming_uniform_(B, a=math.sqrt(5))
            self.register_buffer(f"A_{key}", A.to(dtype=dtype, device=device))
            self.register_buffer(f"B_{key}", B.to(dtype=dtype, device=device))
            self._keys[key] = key
        return getattr(self, f"A_{key}"), getattr(self, f"B_{key}")


class VeraLinear(nn.Module):
    """VeRA: frozen shared A, B plus two trainable scaling vectors, so Delta W = diag(lb) B diag(ld) A."""

    def __init__(self, base: nn.Linear, A, B, alpha=None, scale="lora"):
        super().__init__()
        self.weight = base.weight
        self.weight.requires_grad = False
        self.bias = base.bias
        if self.bias is not None:
            self.bias.requires_grad = False
        r = A.shape[0]
        self.r = r
        self.alpha = float(r if alpha is None else alpha)
        self.scale = scaling(self.alpha, r, scale)
        self.merged = False
        self.register_buffer("A", A)
        self.register_buffer("B", B)
        self.lambda_d = nn.Parameter(torch.zeros(r, dtype=base.weight.dtype))
        self.lambda_b = nn.Parameter(torch.ones(base.weight.shape[0], dtype=base.weight.dtype))

    def forward(self, x):
        y = nn.functional.linear(x, self.weight, self.bias)
        if self.merged:
            return y
        z = (x @ self.A.t()) * self.lambda_d
        return y + (z @ self.B.t()) * self.lambda_b * self.scale

    def delta(self):
        return self.scale * ((self.B * self.lambda_b[:, None]) @ (self.A * self.lambda_d[:, None]))

    def merge(self):
        if not self.merged:
            self.weight.data += self.delta()
            self.merged = True
        return self

    def unmerge(self):
        if self.merged:
            self.weight.data -= self.delta()
            self.merged = False
        return self


def _swap(model, name, new):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


def _targets(name, target_modules):
    leaf = name.split(".")[-1]
    return leaf in target_modules or any(name.endswith(t) for t in target_modules)


def apply_lora(model, target_modules=ALL_LINEAR, r=16, alpha=32, dropout=0.0,
               scale="lora", init="lora"):
    """Replace matching nn.Linear modules with LoraLinear. Returns the number wrapped."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and _targets(name, target_modules):
            _swap(model, name, LoraLinear(mod, r=r, alpha=alpha, dropout=dropout,
                                          scale=scale, init=init))
            n += 1
    return n


def apply_vera(model, target_modules=ALL_LINEAR, r=16, alpha=32, scale="lora"):
    for p in model.parameters():
        p.requires_grad = False
    bank = VeraBank()
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and _targets(name, target_modules):
            out, inn = mod.weight.shape
            A, B = bank.pair(out, inn, r, mod.weight.dtype, mod.weight.device)
            _swap(model, name, VeraLinear(mod, A, B, alpha=alpha, scale=scale))
            n += 1
    model._vera_bank = bank
    return n, bank


def merge_all(model):
    for m in model.modules():
        if hasattr(m, "merge") and hasattr(m, "merged"):
            m.merge()
    return model


def unmerge_all(model):
    for m in model.modules():
        if hasattr(m, "unmerge") and hasattr(m, "merged"):
            m.unmerge()
    return model


def trainable(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return n, n / max(tot, 1)


# [listing: loraplus]
def make_loraplus(model, lr, ratio=16, wd=0.0):
    """AdamW with a larger learning rate on B than on A, as in LoRA+."""
    buckets = {"A": [], "B": [], "other": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = "A" if (n.endswith(".A") or "lora_A" in n) else "B" if (n.endswith(".B") or "lora_B" in n) else "other"
        buckets[key].append(p)
    groups = [dict(params=buckets["A"], lr=lr, lr_mult=1.0),
              dict(params=buckets["B"], lr=lr * ratio, lr_mult=ratio),
              dict(params=buckets["other"], lr=lr, lr_mult=1.0)]
    return torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, weight_decay=wd)
# [/listing]
