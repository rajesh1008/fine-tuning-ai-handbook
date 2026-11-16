"""NF4 quantisation, QLoRA, DoRA and the rest of the PEFT family, for Chapter 19.

NF4 and double quantisation are implemented from scratch. bitsandbytes is not
required (and is not present on a CPU-only box). QLoRA stores the frozen base
in packed 4-bit codes, dequantises in the forward and again in the backward,
and trains only the LoRA factors. DoRA adds a trainable magnitude vector.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import math, os, tempfile, torch
from torch import nn
from torch.autograd import Function
from .lora_from_scratch import (
    ALL_LINEAR, ATTENTION, LoraLinear, apply_lora, scaling, trainable, _swap, _targets,
)

# Official 16-level NF4 codebook from Dettmers et al. (2023), QLoRA.
# [listing: codebook]
NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
]
INT4 = [-1.0 + i * (2.0 / 15.0) for i in range(16)]  # uniform 16-level grid on [-1, 1]
# [/listing]


def codebook_tensor(kind="nf4", device=None, dtype=torch.float32):
    vals = NF4 if kind == "nf4" else INT4
    return torch.tensor(vals, device=device, dtype=dtype)


def _pad_to(x, block):
    n = x.numel()
    pad = (block - n % block) % block
    if pad:
        x = torch.cat([x, x.new_zeros(pad)])
    return x, n, pad


def pack_nibbles(idx):
    """Pack a 1-D tensor of 4-bit indices (even length) into uint8 bytes."""
    idx = idx.to(torch.uint8).view(-1, 2)
    return (idx[:, 0] << 4) | idx[:, 1]


def unpack_nibbles(packed):
    packed = packed.view(-1)
    return torch.stack([packed >> 4, packed & 0x0F], dim=1).reshape(-1).long()


# [listing: quantize]
def quantize(weight, kind="nf4", block=64, double=True, dq_block=256):
    """Quantise `weight` to 4-bit codes plus (optionally double-quantised) scales."""
    book = codebook_tensor(kind, weight.device, torch.float32)
    flat, n, _ = _pad_to(weight.detach().float().reshape(-1), block)
    blocks = flat.view(-1, block)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
    normed = blocks / absmax[:, None]
    idx = (normed.unsqueeze(-1) - book).abs().argmin(dim=-1).reshape(-1)
    packed = pack_nibbles(idx)
    if double:
        scale_q, scale2, n_scale = _q8_unsigned(absmax, dq_block)
        return packed, scale_q, scale2, n, n_scale, tuple(weight.shape)
    return packed, absmax, None, n, absmax.numel(), tuple(weight.shape)
# [/listing]


def _q8_unsigned(x, block):
    flat, n, _ = _pad_to(x.reshape(-1).float(), block)
    blocks = flat.view(-1, block)
    scale = blocks.amax(dim=1).clamp(min=1e-12) / 255.0
    q = (blocks / scale[:, None]).round().clamp(0, 255).to(torch.uint8)
    return q.reshape(-1), scale, n


def _dq8_unsigned(q, scale, n, block):
    blocks = q.float().view(-1, block)
    return (blocks * scale[:, None]).reshape(-1)[:n]


# [listing: dequantize]
def dequantize(packed, scales, scale2, n, shape, kind="nf4", block=64,
               double=True, dq_block=256, broken=False, device=None, dtype=None):
    """Restore a floating-point tensor from packed 4-bit codes and scales."""
    book = codebook_tensor(kind, device=device or packed.device)
    idx = unpack_nibbles(packed)[: math.ceil(n / block) * block]
    if double:
        if broken:
            absmax = scales.float()[: math.ceil(n / block)]          # injected failure
        else:
            absmax = _dq8_unsigned(scales, scale2, math.ceil(n / block), dq_block)
    else:
        absmax = scales.float()[: math.ceil(n / block)]
    vals = book[idx].view(-1, block) * absmax[:, None]
    out = vals.reshape(-1)[:n]
    return out.view(*shape).to(dtype=dtype or book.dtype)
# [/listing]


def stored_bytes(n, block=64, double=True, dq_block=256):
    """Bytes for packed codes plus scales, for `n` weight elements."""
    n_pad = math.ceil(n / block) * block
    codes = n_pad // 2
    n_scale = math.ceil(n / block)
    if double:
        n_s_pad = math.ceil(n_scale / dq_block) * dq_block
        return codes + n_s_pad + 4 * math.ceil(n_scale / dq_block)
    return codes + 4 * n_scale


def rmse(a, b):
    return float((a.float() - b.float()).pow(2).mean().sqrt())


class QLoraFn(Function):
    """Dequantise in forward, dequantise again in backward, never keep a full W in the tape."""

    @staticmethod
    def forward(ctx, x, A, B, packed, scales, scale2, bias, lora_scale,
                kind, block, double, dq_block, broken, shape, n):
        W = dequantize(packed, scales, scale2, n, shape, kind, block, double,
                       dq_block, broken, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x, A, B, packed, scales, scale2, torch.tensor(n))
        ctx.meta = dict(lora_scale=lora_scale, kind=kind, block=block, double=double,
                        dq_block=dq_block, broken=broken, shape=shape, has_bias=bias is not None)
        y = nn.functional.linear(x, W, bias)
        if A is not None:
            y = y + lora_scale * (x @ A.t() @ B.t())
        return y

    @staticmethod
    def backward(ctx, grad_y):
        x, A, B, packed, scales, scale2, n_t = ctx.saved_tensors
        m = ctx.meta
        W = dequantize(packed, scales, scale2, int(n_t), m["shape"], m["kind"], m["block"],
                       m["double"], m["dq_block"], m["broken"], device=x.device, dtype=x.dtype)
        gy = grad_y
        grad_x = gy @ W
        grad_A = grad_B = None
        if A is not None and A.requires_grad:
            scale = m["lora_scale"]
            flat_x = x.reshape(-1, x.shape[-1])
            flat_gy = gy.reshape(-1, gy.shape[-1])
            z = flat_x @ A.t()
            grad_B = scale * (flat_gy.t() @ z)
            grad_A = scale * ((flat_gy @ B).t() @ flat_x)
            grad_x = grad_x + scale * ((gy @ B) @ A)
        return (grad_x, grad_A, grad_B, None, None, None, None, None,
                None, None, None, None, None, None, None)


class QLoraLinear(nn.Module):
    """Frozen NF4 (or INT4) weight plus a trainable LoRA residual, the QLoRA layer."""

    def __init__(self, base: nn.Linear, r=16, alpha=32, kind="nf4", block=64,
                 double=True, dq_block=256, broken=False, scale="lora", init="lora"):
        super().__init__()
        self.r, self.kind, self.block = r, kind, block
        self.double, self.dq_block, self.broken = double, dq_block, broken
        self.alpha = float(r if alpha is None else alpha)
        self.scale = scaling(self.alpha, r, scale) if r else 1.0
        packed, scales, scale2, n, n_scale, shape = quantize(
            base.weight, kind=kind, block=block, double=double, dq_block=dq_block)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("scale2", scale2 if scale2 is not None else torch.zeros(0))
        self.n = n
        self.weight_shape = shape
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None
        if r:
            inn, out = shape[1], shape[0]
            self.A = nn.Parameter(torch.empty(r, inn, dtype=base.weight.dtype))
            self.B = nn.Parameter(torch.empty(out, r, dtype=base.weight.dtype))
            if init == "lora":
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                nn.init.zeros_(self.B)
            else:
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        else:
            self.register_parameter("A", None)
            self.register_parameter("B", None)

    def dequant_weight(self, dtype=None, broken=None):
        return dequantize(self.packed, self.scales, self.scale2, self.n, self.weight_shape,
                          self.kind, self.block, self.double, self.dq_block,
                          self.broken if broken is None else broken,
                          device=self.packed.device, dtype=dtype)

    def stored_bytes(self):
        return stored_bytes(self.n, self.block, self.double, self.dq_block) + (
            0 if self.bias is None else self.bias.numel() * self.bias.element_size())

    # [listing: qlora-forward]
    def forward(self, x):
        return QLoraFn.apply(
            x, self.A, self.B, self.packed, self.scales, self.scale2, self.bias,
            self.scale, self.kind, self.block, self.double, self.dq_block,
            self.broken, self.weight_shape, self.n)
    # [/listing]

    def delta(self):
        if self.A is None:
            return torch.zeros(self.weight_shape, device=self.packed.device)
        return self.scale * (self.B @ self.A)


class DoraLinear(nn.Module):
    """DoRA: train a magnitude vector and a LoRA residual on the direction of W."""

    def __init__(self, base: nn.Linear, r=16, alpha=32, scale="lora", init="lora",
                 quantized=False, kind="nf4", block=64, double=True, dq_block=256,
                 broken=False):
        super().__init__()
        self.quantized = quantized
        if quantized:
            self.base = QLoraLinear(base, r=r, alpha=alpha, kind=kind, block=block,
                                    double=double, dq_block=dq_block, broken=broken,
                                    scale=scale, init=init)
            W0 = self.base.dequant_weight()
            self.A, self.B = self.base.A, self.base.B
            self.scale = self.base.scale
            self.bias = self.base.bias
        else:
            self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
            if base.bias is not None:
                self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
            else:
                self.bias = None
            out, inn = base.weight.shape
            self.A = nn.Parameter(torch.empty(r, inn, dtype=base.weight.dtype))
            self.B = nn.Parameter(torch.empty(out, r, dtype=base.weight.dtype))
            self.alpha = float(r if alpha is None else alpha)
            self.scale = scaling(self.alpha, r, scale)
            if init == "lora":
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                nn.init.zeros_(self.B)
            else:
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
            W0 = self.weight
        # [listing: dora]
        self.m = nn.Parameter(W0.detach().norm(p=2, dim=1))
        # [/listing]

    def _W0(self):
        return self.base.dequant_weight() if self.quantized else self.weight

    def forward(self, x):
        V = self._W0() + self.scale * (self.B @ self.A)
        direction = V / V.norm(p=2, dim=1, keepdim=True).clamp(min=1e-6)
        return nn.functional.linear(x, direction * self.m.unsqueeze(1), self.bias)


class IA3QKV(nn.Module):
    """IA3 on a fused QKV map: learnable scales on K and V, Q left alone."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        h = base.weight.shape[0] // 3
        self.hidden = h
        self.k_scale = nn.Parameter(torch.ones(h, dtype=base.weight.dtype))
        self.v_scale = nn.Parameter(torch.ones(h, dtype=base.weight.dtype))

    def forward(self, x):
        y = nn.functional.linear(x, self.weight, self.bias)
        q, k, v = y.split(self.hidden, dim=-1)
        return torch.cat([q, k * self.k_scale, v * self.v_scale], dim=-1)


class IA3FFN(nn.Module):
    """IA3 on the MLP up-projection: a learned per-channel scale on the activation."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.bias = None if base.bias is None else nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        self.scale = nn.Parameter(torch.ones(base.weight.shape[0], dtype=base.weight.dtype))

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias) * self.scale


def apply_qlora(model, target_modules=ALL_LINEAR, r=16, alpha=32, kind="nf4",
                block=64, double=True, dq_block=256, broken=False, scale="lora", init="lora"):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and _targets(name, target_modules):
            _swap(model, name, QLoraLinear(mod, r=r, alpha=alpha, kind=kind, block=block,
                                           double=double, dq_block=dq_block, broken=broken,
                                           scale=scale, init=init))
            n += 1
    return n


def apply_dora(model, target_modules=ALL_LINEAR, r=16, alpha=32, scale="lora",
               init="lora", quantized=False, kind="nf4", block=64, double=True,
               dq_block=256, broken=False):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and _targets(name, target_modules):
            _swap(model, name, DoraLinear(mod, r=r, alpha=alpha, scale=scale, init=init,
                                          quantized=quantized, kind=kind, block=block,
                                          double=double, dq_block=dq_block, broken=broken))
            n += 1
    return n


def apply_ia3(model):
    """IA3: scale K and V of each fused QKV, and the MLP up-projection, then freeze the rest."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf == "query_key_value":
            _swap(model, name, IA3QKV(mod)); n += 1
        elif leaf == "dense_h_to_4h":
            _swap(model, name, IA3FFN(mod)); n += 1
    return n


class PromptedModel(nn.Module):
    """Prompt tuning: a short learned prefix in embedding space, base weights frozen."""

    def __init__(self, model, n_tokens=16, seed=0):
        super().__init__()
        self.model = model
        self.n_tokens = n_tokens
        self.config = model.config
        self.generation_config = getattr(model, "generation_config", None)
        for p in model.parameters():
            p.requires_grad = False
        emb = model.get_input_embeddings().weight
        g = torch.Generator(device=emb.device)
        g.manual_seed(seed)
        idx = torch.randint(0, emb.size(0), (n_tokens,), generator=g)
        self.prompt = nn.Parameter(emb[idx].detach().clone())

    def _prefixed(self, input_ids, attention_mask, inputs_embeds, kwargs):
        if inputs_embeds is None:
            inputs_embeds = self.model.get_input_embeddings()(input_ids)
        B, T, _ = inputs_embeds.shape
        inputs_embeds = torch.cat([self.prompt.unsqueeze(0).expand(B, -1, -1), inputs_embeds], dim=1)
        if attention_mask is None:
            attention_mask = torch.ones(B, T, device=inputs_embeds.device, dtype=torch.long)
        attention_mask = torch.cat(
            [attention_mask.new_ones(B, self.n_tokens), attention_mask], dim=1)
        kwargs.pop("position_ids", None)
        return inputs_embeds, attention_mask, kwargs

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        inputs_embeds, attention_mask, kwargs = self._prefixed(
            input_ids, attention_mask, inputs_embeds, kwargs)
        out = self.model(input_ids=None, inputs_embeds=inputs_embeds,
                         attention_mask=attention_mask, **kwargs)
        # Drop the prefix logits so the remaining T positions line up with the original ids.
        if hasattr(out, "logits") and out.logits.size(1) != (input_ids.size(1) if input_ids is not None else out.logits.size(1)):
            out.logits = out.logits[:, self.n_tokens:]
        return out

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, max_new_tokens=72,
                 eos_token_id=None, pad_token_id=None, do_sample=False, **kw):
        self.eval()
        B, T = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones(B, T, device=device, dtype=torch.long)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        out_ids = input_ids
        am = attention_mask
        for _ in range(max_new_tokens):
            logits = self.forward(out_ids, attention_mask=am).logits[:, -1]
            nxt = logits.argmax(dim=-1)
            if pad_token_id is not None:
                nxt = torch.where(finished, torch.full_like(nxt, pad_token_id), nxt)
            out_ids = torch.cat([out_ids, nxt.unsqueeze(1)], dim=1)
            am = torch.cat([am, (~finished).long().unsqueeze(1)], dim=1)
            if eos_token_id is not None:
                finished = finished | (nxt == eos_token_id)
                if bool(finished.all()):
                    break
        return out_ids

    def gradient_checkpointing_enable(self, *a, **k):
        return self.model.gradient_checkpointing_enable(*a, **k) if hasattr(self.model, "gradient_checkpointing_enable") else None


class PrefixAttention(nn.Module):
    """Prefix tuning: trainable K and V prefixes, prepended after rotary embeddings."""

    def __init__(self, attn, prefix_len=16):
        super().__init__()
        self.attn = attn
        self.prefix_len = prefix_len
        heads = attn.config.num_attention_heads
        dim = attn.head_size
        self.prefix_k = nn.Parameter(torch.zeros(1, heads, prefix_len, dim))
        self.prefix_v = nn.Parameter(torch.zeros(1, heads, prefix_len, dim))
        nn.init.normal_(self.prefix_k, std=0.02)
        nn.init.normal_(self.prefix_v, std=0.02)

    def forward(self, hidden_states, attention_mask, layer_past=None,
                position_embeddings=None, **kwargs):
        from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.models.gpt_neox.modeling_gpt_neox import eager_attention_forward
        attn = self.attn
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, 3 * attn.head_size)
        qkv = attn.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        first = layer_past is None or (hasattr(layer_past, "get_seq_length") and layer_past.get_seq_length(attn.layer_idx) == 0)
        if first:
            B = key_states.size(0)
            key_states = torch.cat([self.prefix_k.expand(B, -1, -1, -1), key_states], dim=2)
            value_states = torch.cat([self.prefix_v.expand(B, -1, -1, -1), value_states], dim=2)
            attention_mask = _extend_key_mask(attention_mask, self.prefix_len)
        if layer_past is not None:
            key_states, value_states = layer_past.update(key_states, value_states, attn.layer_idx)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            attn.config._attn_implementation, eager_attention_forward)
        attn_output, attn_weights = attention_interface(
            attn, query_states, key_states, value_states, attention_mask,
            scaling=attn.scaling, dropout=0.0 if not self.training else attn.attention_dropout,
            **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return attn.dense(attn_output), attn_weights


def _extend_key_mask(mask, prefix_len):
    if mask is None:
        return None
    shape = list(mask.shape)
    shape[-1] = prefix_len
    if mask.dtype == torch.bool:
        # In recent transformers a True entry is usually the padded/masked position.
        pre = torch.zeros(shape, dtype=torch.bool, device=mask.device)
    else:
        pre = torch.zeros(shape, dtype=mask.dtype, device=mask.device)
    return torch.cat([pre, mask], dim=-1)


def apply_prefix(model, prefix_len=16):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    layers = model.gpt_neox.layers if hasattr(model, "gpt_neox") else model.model.layers
    for layer in layers:
        layer.attention = PrefixAttention(layer.attention, prefix_len=prefix_len)
        n += 1
    return n


def apply_prompt(model, n_tokens=16, seed=0):
    return PromptedModel(model, n_tokens=n_tokens, seed=seed)


def layer_snr(layer):
    """Spectrum's per-layer signal-to-noise: mean(W^2) / var(W) over the layer's weights."""
    flats = [p.detach().float().reshape(-1) for p in layer.parameters() if p.ndim >= 2]
    w = torch.cat(flats)
    var = float(w.var().clamp(min=1e-12))
    return float((w * w).mean()) / var


def spectrum_select(model, keep=3):
    """Return the indices of the `keep` highest-SNR transformer blocks."""
    layers = list(model.gpt_neox.layers)
    scores = [(i, layer_snr(layer)) for i, layer in enumerate(layers)]
    scores.sort(key=lambda t: t[1], reverse=True)
    return [i for i, _ in scores[:keep]], scores


def freeze_all_but_layers(model, indices):
    for p in model.parameters():
        p.requires_grad = False
    layers = list(model.gpt_neox.layers)
    for i in indices:
        for p in layers[i].parameters():
            p.requires_grad = True
    return model


class GaLoreAdamW(torch.optim.Optimizer):
    """GaLore: AdamW on a low-rank projection of each 2-D gradient, full-rank weights."""

    def __init__(self, named_params, lr=1e-3, rank=32, gap=32, scale=0.25,
                 betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        hidden, other = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            is_hidden = p.ndim == 2 and "embed" not in name and "lm_head" not in name
            (hidden if is_hidden else other).append(p)
        super().__init__(
            [dict(params=hidden, galore=True), dict(params=other, galore=False)],
            dict(lr=lr, rank=rank, gap=gap, scale=scale, betas=betas, eps=eps,
                 weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            rank, gap, proj_scale = group["rank"], group["gap"], group["scale"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                st = self.state[p]
                if group["galore"]:
                    if not st:
                        st["step"] = 0
                    st["step"] += 1
                    if ("P" not in st) or (st["step"] % gap == 1):
                        # Project along the smaller side, as in Zhao et al. (2024).
                        if g.shape[0] >= g.shape[1]:
                            # right projection: G = G @ Q, Q is (n, r)
                            try:
                                _, _, Vh = torch.linalg.svd(g, full_matrices=False)
                            except Exception:
                                Vh = torch.eye(g.shape[1], device=g.device, dtype=g.dtype)[:min(rank, g.shape[1])]
                                # if svd fails, fall back to a truncated identity
                            Q = Vh[:min(rank, Vh.shape[0]), :].t().contiguous()
                            st["side"] = "right"
                            st["P"] = Q
                        else:
                            try:
                                U, _, _ = torch.linalg.svd(g, full_matrices=False)
                            except Exception:
                                U = torch.eye(g.shape[0], device=g.device, dtype=g.dtype)
                            P = U[:, :min(rank, U.shape[1])].contiguous()
                            st["side"] = "left"
                            st["P"] = P
                    P = st["P"]
                    if st["side"] == "right":
                        g_low = g @ P
                    else:
                        g_low = P.t() @ g
                    if "m" not in st:
                        st["m"] = torch.zeros_like(g_low)
                        st["v"] = torch.zeros_like(g_low)
                    st["m"].mul_(b1).add_(g_low, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(g_low, g_low, value=1 - b2)
                    t = st["step"]
                    mh, vh = st["m"] / (1 - b1 ** t), st["v"] / (1 - b2 ** t)
                    upd = (mh / (vh.sqrt() + eps)) * proj_scale
                    if st["side"] == "right":
                        upd = upd @ P.t()
                    else:
                        upd = P @ upd
                    if wd:
                        p.data.add_(p.data, alpha=-lr * wd)
                    p.data.add_(upd.to(p.dtype), alpha=-lr)
                else:
                    if not st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(g)
                        st["v"] = torch.zeros_like(g)
                    st["step"] += 1
                    st["m"].mul_(b1).add_(g, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                    t = st["step"]
                    mh, vh = st["m"] / (1 - b1 ** t), st["v"] / (1 - b2 ** t)
                    if wd:
                        p.data.add_(p.data, alpha=-lr * wd)
                    p.data.add_(mh / (vh.sqrt() + eps), alpha=-lr)


class PagedAdamW(torch.optim.Optimizer):
    """Teaching stand-in for a paged optimiser: moments live in a memory-mapped file.

    bitsandbytes' paged AdamW uses CUDA unified memory so GPU-side moments can be
    evicted to host RAM under pressure. This CPU version puts the moments in a
    tempfile so the chapter can show where the bytes go. It is not a CUDA pager.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._path = tempfile.mkdtemp(prefix="paged_adamw_")
        self._maps = {}

    def _page(self, p, name, like):
        import numpy as np
        key = (id(p), name)
        if key not in self._maps:
            path = os.path.join(self._path, f"{id(p)}_{name}.dat")
            mm = np.memmap(path, dtype="float32", mode="w+", shape=(like.numel(),))
            mm[:] = 0
            arr = torch.from_numpy(mm)
            self._maps[key] = arr
        return self._maps[key]

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float().reshape(-1)
                st = self.state[p]
                if not st:
                    st["step"] = 0
                st["step"] += 1
                m = self._page(p, "m", g)
                v = self._page(p, "v", g)
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                t = st["step"]
                mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
                if wd:
                    p.data.add_(p.data, alpha=-lr * wd)
                p.data.reshape(-1).add_(mh / (vh.sqrt() + eps), alpha=-lr)

    def page_bytes(self):
        return sum(v.numel() * 4 for v in self._maps.values())


def memory_report(model, opt=None, n_params=None):
    """Component memory in bytes: stored base, adapters, optimiser, one-layer dequant workspace."""
    base = adapters = workspace = 0
    max_linear = 0
    n_tr = 0
    for m in model.modules():
        if isinstance(m, QLoraLinear):
            base += m.stored_bytes()
            if m.A is not None:
                adapters += m.A.numel() * m.A.element_size() + m.B.numel() * m.B.element_size()
            max_linear = max(max_linear, m.n * 4)  # fp32 workspace
        elif isinstance(m, DoraLinear):
            if m.quantized:
                base += m.base.stored_bytes()
                max_linear = max(max_linear, m.base.n * 4)
            else:
                base += m.weight.numel() * m.weight.element_size()
                if m.bias is not None:
                    base += m.bias.numel() * m.bias.element_size()
            adapters += m.A.numel() * m.A.element_size() + m.B.numel() * m.B.element_size()
            adapters += m.m.numel() * m.m.element_size()
        elif isinstance(m, (IA3QKV, IA3FFN)):
            base += m.weight.numel() * m.weight.element_size()
            if m.bias is not None:
                base += m.bias.numel() * m.bias.element_size()
    # leftover parameters (embeddings, norms, unwrapped linears, prompts, prefixes)
    seen_ptr = set()
    for m in model.modules():
        for p in m.parameters(recurse=False):
            seen_ptr.add(p.data_ptr())
        for _, b in m.named_buffers(recurse=False):
            if torch.is_tensor(b):
                seen_ptr.add(b.data_ptr())
    # Simpler pass: classify every parameter
    base_p = adapters_p = 0
    for name, p in model.named_parameters():
        nbytes = p.numel() * p.element_size()
        if p.requires_grad:
            adapters_p += nbytes
            n_tr += p.numel()
        else:
            base_p += nbytes
    # Buffers (packed NF4, scales) are the quantized base; they are not in parameters.
    buf = 0
    for name, b in model.named_buffers():
        if torch.is_tensor(b):
            buf += b.numel() * b.element_size()
    opt_bytes = 0
    if opt is not None:
        from kiln.train.hparams import state_bytes
        opt_bytes = state_bytes(opt)
        if hasattr(opt, "page_bytes"):
            opt_bytes += opt.page_bytes()
    # Prefer the parameter/buffer accounting, which does not double-count.
    return {
        "base_frozen_params": base_p,
        "base_buffers": buf,
        "adapters": adapters_p,
        "optimiser": opt_bytes,
        "workspace": max_linear,
        "trainable": n_tr,
        "total_train": base_p + buf + adapters_p + opt_bytes + max_linear,
    }


def envelope_70b(lora_frac=0.008, seq=2048, batch=1, checkpointing=True):
    """Back-of-envelope training memory for a 70B dense model, in GiB."""
    GB = 1024 ** 3
    params, layers, hidden = 70e9, 80, 8192
    train = params * lora_frac
    act = batch * seq * hidden * (2 if checkpointing else 34) * layers  # bf16 bytes, rough
    def pack(weights, grads, opt, master, activations):
        parts = dict(weights=weights / GB, grads=grads / GB, optimiser=opt / GB,
                     master=master / GB, activations=activations / GB)
        parts["total"] = sum(parts.values()) * 1.10
        return parts
    full = pack(params * 2, params * 2, params * 8, params * 4, act)
    lora = pack(params * 2, train * 2, train * 8, train * 4, act)
    # NF4 codes (0.5 B) + double-quant scales: ~0.5 + 1/64 + 4/(64*256) bytes per param
    nf4 = params * stored_bytes(10_000_000) / 10_000_000
    qlora = pack(nf4, train * 2, train * 8, train * 4, act)
    qlora_paged = pack(nf4, train * 2, 0.0, train * 4, act)  # moments evicted from the GPU bill
    # full NF4 + GaLore-style low-rank optimiser on all hidden weights (rank fraction ~1/4)
    galore = pack(params * 2, params * 2, params * 8 * 0.25, params * 4, act)
    return dict(full=full, lora=lora, qlora=qlora, qlora_paged=qlora_paged, galore=galore,
                nf4_bytes_per_param=nf4 / params, lora_frac=lora_frac)
