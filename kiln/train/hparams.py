"""Hyperparameters, schedules, optimisers and a small training loop for Chapter 16.

The loop is deliberately short and explicit so the learning-rate schedule, the
gradient-accumulation scale and the optimiser step can be shown (and broken)
one line at a time. Fine-tuning itself still uses the same Pythia-14M + Juno
Scribe data as Chapter 15.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
import math, time, random, torch
from torch.utils.data import DataLoader

# [listing: schedule]
def lr_at(step, total, peak, warmup, kind="cosine"):
    """Return the learning rate for a 0-based step. Warm-up is linear from 0."""
    s = step + 1
    if s <= warmup:
        return peak * s / max(1, warmup)
    if kind == "constant":
        return peak
    t = min(1.0, (s - warmup) / max(1, total - warmup))
    if kind == "linear":
        return peak * (1.0 - t)
    return 0.5 * peak * (1.0 + math.cos(math.pi * t))     # cosine to zero
# [/listing]


def q8(x, block=2048):
    """Quantise a vector to int8 with one scale per block of `block` elements."""
    flat = x.detach().float().reshape(-1)
    n = flat.numel()
    pad = (block - n % block) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(-1, block)
    scale = blocks.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = (blocks / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return q, scale, n


def dq8(q, scale, n):
    return (q.float() * scale[:, None]).reshape(-1)[:n]


class AdamW8bit(torch.optim.Optimizer):
    """Block-wise 8-bit AdamW: first and second moments stored as int8 plus a scale.

    This is a CPU stand-in for bitsandbytes, which needs a CUDA GPU. The update is
    the same as AdamW; only the stored moments are compressed (Dettmers et al., 2022).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, block=2048):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                      weight_decay=weight_decay, block=block))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd, block = (group["lr"], group["betas"], group["eps"],
                                            group["weight_decay"], group["block"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float().reshape(-1)
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"], st["ms"], st["n"] = q8(torch.zeros_like(g), block)
                    st["v"], st["vs"], _ = q8(torch.zeros_like(g), block)
                st["step"] += 1
                t, n = st["step"], st["n"]
                m = b1 * dq8(st["m"], st["ms"], n) + (1 - b1) * g
                v = b2 * dq8(st["v"], st["vs"], n) + (1 - b2) * g * g
                st["m"], st["ms"], _ = q8(m, block)
                st["v"], st["vs"], _ = q8(v, block)
                mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
                if wd:
                    p.data.add_(p.data, alpha=-lr * wd)
                p.data.reshape(-1).add_(mh / (vh.sqrt() + eps), alpha=-lr)


# [listing: muon-split]
def split_muon(model):
    """Muon is for hidden 2-D weights only; embeddings, norms and biases stay on AdamW."""
    muon, other = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        hidden = p.ndim == 2 and "embed" not in name and "lm_head" not in name
        (muon if hidden else other).append(p)
    return muon, other
# [/listing]


class Combined:
    """Step several optimisers as one, so Muon and AdamW can share a schedule."""

    def __init__(self, *opts):
        self.opts = opts

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    @property
    def state(self):
        out = {}
        for o in self.opts:
            out.update(o.state)
        return out


def make_optim(model, name, lr, wd=0.0):
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    if name == "adamw8bit":
        return AdamW8bit(params, lr=lr, weight_decay=wd)
    if name == "muon":
        muon, other = split_muon(model)
        return Combined(
            torch.optim.Muon(muon, lr=lr, weight_decay=wd, momentum=0.95,
                             adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW(other, lr=lr, weight_decay=wd, betas=(0.9, 0.999)),
        )
    raise ValueError(name)


def state_bytes(opt):
    """Bytes held in optimiser state tensors (moments, scales, buffers)."""
    n = 0
    for st in opt.state.values():
        for v in st.values():
            if torch.is_tensor(v):
                n += v.numel() * v.element_size()
    return n


def collate(rows, pad):
    L = max(len(r["input_ids"]) for r in rows)
    ids, cm, am = [], [], []
    for r in rows:
        n = L - len(r["input_ids"])
        ids.append(r["input_ids"] + [pad] * n)
        cm.append(r["completion_mask"] + [0] * n)
        am.append([1] * len(r["input_ids"]) + [0] * n)
    return {k: torch.tensor(v) for k, v in
            {"input_ids": ids, "completion_mask": cm, "attention_mask": am}.items()}


# [listing: token-loss]
def token_losses(model, batch):
    """Per-token cross-entropy on the shifted sequence, plus the shifted completion mask."""
    ids, am = batch["input_ids"], batch["attention_mask"]
    logits = model(ids, attention_mask=am).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        ids[:, 1:].reshape(-1), reduction="none").view(ids.size(0), -1)
    return loss, batch["completion_mask"][:, 1:].float()
# [/listing]


# [listing: scale]
def scaled_loss(parts, how):
    """Combine micro-batch (loss, mask) pairs. `how` is token, micro or none."""
    if how == "token":
        tot = sum((lp * cm).sum() for lp, cm in parts)
        n = sum(cm.sum() for lp, cm in parts)
        return tot / n.clamp(min=1), float(tot.detach()), float(n.detach())
    means = [(lp * cm).sum() / cm.sum().clamp(min=1) for lp, cm in parts]
    stacked = torch.stack(means)
    if how == "micro":
        return stacked.mean(), float(stacked.detach().sum()), float(stacked.numel())
    return stacked.sum(), float(stacked.detach().sum()), float(stacked.numel())   # 'none': no divide
# [/listing]


def grad_norm(model):
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float(p.grad.detach().float().pow(2).sum())
    return math.sqrt(sq)


class Trace:
    """Record trainer-style callback hooks so the chapter can print one step's lifecycle."""

    def __init__(self):
        self.events = []

    def fire(self, name, step):
        self.events.append((name, step))


class EarlyStop:
    """Stop once the monitored training loss falls below a threshold."""

    def __init__(self, threshold):
        self.threshold, self.stopped_at = threshold, None

    def should_stop(self, step, loss):
        if self.stopped_at is None and loss < self.threshold:
            self.stopped_at = step
            return True
        return False


class PatienceStop:
    """Stop when a held-out score has not improved for `patience` checks."""

    def __init__(self, patience):
        self.patience, self.best, self.wait, self.stopped_at = patience, -1.0, 0, None

    def check(self, step, score):
        if score > self.best:
            self.best, self.wait = score, 0
            return False
        self.wait += 1
        if self.wait >= self.patience:
            self.stopped_at = step
            return True
        return False


# [listing: loop]
def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def apply_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_mult", 1.0)
# [/listing]


def train(model, tok, ds, log, steps=60, mb=4, accum=2, lr=1e-3, warmup=6,
          sched="cosine", wd=0.0, clip=1.0, seed=0, optim="adamw", scale="token",
          early=None, trace=None, peft_config=None, on_step=None, make_optim_fn=None):
    """Run `steps` optimiser updates. Returns history, seconds and the optimiser."""
    random.seed(seed)
    torch.manual_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    if peft_config is not None:
        from peft import get_peft_model
        model = get_peft_model(model, peft_config)
    opt = make_optim_fn(model) if make_optim_fn is not None else make_optim(model, optim, lr, wd)
    loader = DataLoader(ds, batch_size=mb, shuffle=True, drop_last=True,
                        generator=g, collate_fn=lambda rows: collate(rows, tok.pad_token_id))
    batches = cycle(loader)
    hist, t0 = [], time.time()
    if trace:
        trace.fire("on_train_begin", 0)
        trace.fire("on_epoch_begin", 0)
    model.train()
    for step in range(steps):
        if trace:
            trace.fire("on_step_begin", step + 1)
        apply_lr(opt, lr_at(step, steps, lr, warmup, sched))
        opt.zero_grad(set_to_none=True)
        parts = []
        for _ in range(accum):
            parts.append(token_losses(model, next(batches)))
        loss, raw, denom = scaled_loss(parts, scale)
        loss.backward()
        if trace:
            trace.fire("on_backward_end", step + 1)
        pre = grad_norm(model)
        if clip and clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if trace:
            trace.fire("on_optimizer_step", step + 1)
        rec = {"step": step + 1, "loss": float(loss.detach()), "raw": raw,
               "denom": denom, "lr": opt.param_groups[0]["lr"], "grad": pre}
        if (step + 1) % 8 == 0 or step == 0 or step + 1 == steps:
            hist.append(rec)
            if trace:
                trace.fire("on_log", step + 1)
        if early is not None and early.should_stop(step + 1, rec["loss"]):
            if not hist or hist[-1]["step"] != step + 1:
                hist.append(rec)
            log(f"  early stop at step {step + 1}, train loss {rec['loss']:.3f} < {early.threshold}")
            break
        if on_step is not None and on_step(step + 1, rec, model):
            if not hist or hist[-1]["step"] != step + 1:
                hist.append(rec)
            log(f"  callback stop at step {step + 1}")
            break
        if trace:
            trace.fire("on_step_end", step + 1)
    if trace:
        trace.fire("on_epoch_end", steps)
        trace.fire("on_train_end", steps)
    return model, hist, time.time() - t0, opt
