"""Train and sample helpers for the Chapter 50 studio: base, LoRA, and control."""
from __future__ import annotations

import math, time
from pathlib import Path

import torch
from torch import nn

from ch49_compat import TinyUNet, UNetConfig
from models_ctrl import StudioUNet
from common import ART, NULL_PROMPT, SEED, T_STEPS
from lora_conv import apply_lora, merge_all, set_lora_scale, trainable, unmerge_all
from models_ctrl import ControlledUNet, TinyControl
from plates import (
    PROMPT_VOCAB, caption, cedar_cells, cedar_house_cells, control_batch,
    gold_batch, house_cells, ordinary_cells, prompt_id,
)


def _cosine_lr(step, steps, lr, warm):
    if step <= warm:
        return lr * step / max(1, warm)
    t = (step - warm) / max(1, steps - warm)
    return 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * t))


def cond_ids(recs, drop_p=0.0, g=None):
    ids = torch.tensor([prompt_id(caption(r)) for r in recs], dtype=torch.long)
    if drop_p > 0:
        mask = torch.rand(len(recs), generator=g) < drop_p
        ids = ids.masked_fill(mask, prompt_id(NULL_PROMPT))
    return ids


def make_unet():
    return StudioUNet(UNetConfig(in_ch=3, n_class=len(PROMPT_VOCAB)))


@torch.no_grad()
def sample_flow(model, recs, n_steps=20, cfg_scale=1.0, seed=SEED, lora_scale=1.0,
                controls=None):
    model.eval()
    set_lora_scale(model, lora_scale)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    x = torch.randn(n, 3, 16, 16, generator=g)
    cond = cond_ids(recs)
    null = torch.full((n,), prompt_id(NULL_PROMPT), dtype=torch.long)
    ctrl = control_batch(recs) if controls is None and _wants_ctrl(model) else controls
    dt = 1.0 / n_steps
    for i in range(n_steps):
        tval = 1.0 - i * dt
        tt = torch.full((n,), tval, dtype=torch.float32)
        v = _fwd(model, x, tt, cond, ctrl)
        if cfg_scale != 1.0:
            v_u = _fwd(model, x, tt, null, ctrl)
            v = v_u + cfg_scale * (v - v_u)
        x = x - v * dt
    return x


def _wants_ctrl(model):
    return isinstance(model, ControlledUNet) or hasattr(model, "control")


def _fwd(model, x, tt, cond, ctrl):
    if _wants_ctrl(model) and ctrl is not None:
        return model(x, tt, cond, t_is_frac=True, ctrl=ctrl)
    return model(x, tt, cond, t_is_frac=True)


def train_flow(name, recs, model=None, steps=400, bs=16, lr=3e-3, seed=SEED,
               drop_p=0.0, log=print):
    torch.manual_seed(seed)
    if model is None:
        model = make_unet()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    best_loss, best_state = float("inf"), None
    hist, t0 = [], time.time()
    model.train()
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [recs[i] for i in idx]
        x0 = gold_batch(batch)
        noise = torch.randn(*x0.shape, generator=g)
        t = torch.rand(len(batch), generator=g)
        xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
        target = noise - x0
        cond = cond_ids(batch, drop_p=drop_p, g=g)
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        pred = model(xt, t, cond, t_is_frac=True)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss, best_state = val, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    n_tr, frac = trainable(model)
    # trainable() after full train: all params train, frac=1
    n_tr = model.n_params()
    path = ART / f"{name}.pt"
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "steps": steps, "wall_s": wall, "params": n_tr,
                "n_class": len(PROMPT_VOCAB), "kind": "flow"}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  "
        f"wall_s {wall}  params {n_tr}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                   "wall_s": wall, "params": n_tr, "hist": hist}


def _flow_loss(model, recs, g, ctrl=False, drop_p=0.0):
    x0 = gold_batch(recs)
    noise = torch.randn(*x0.shape, generator=g)
    t = torch.rand(len(recs), generator=g)
    xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
    target = noise - x0
    cond = cond_ids(recs, drop_p=drop_p, g=g)
    if ctrl:
        pred = model(xt, t, cond, t_is_frac=True, ctrl=control_batch(recs))
    else:
        pred = model(xt, t, cond, t_is_frac=True)
    return torch.nn.functional.mse_loss(pred, target)


def _flow_distill(student, teacher, recs, g):
    """Keep class prompts close to the frozen base, rather than to a fresh paint."""
    x0 = gold_batch(recs)
    noise = torch.randn(*x0.shape, generator=g)
    t = torch.rand(len(recs), generator=g)
    xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
    cond = cond_ids(recs)
    with torch.no_grad():
        target = teacher(xt, t, cond, t_is_frac=True)
    pred = student(xt, t, cond, t_is_frac=True)
    return torch.nn.functional.mse_loss(pred, target)



def _flip_side(rec):
    out = dict(rec)
    out["side"] = "R" if rec["side"] == "L" else "L"
    return out


def _flow_loss_ctrl(model, img_recs, cond_recs, g):
    """Images and control maps keep the true side; the prompt may disagree."""
    x0 = gold_batch(img_recs)
    noise = torch.randn(*x0.shape, generator=g)
    t = torch.rand(len(img_recs), generator=g)
    xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
    target = noise - x0
    cond = cond_ids(cond_recs)
    pred = model(xt, t, cond, t_is_frac=True, ctrl=control_batch(img_recs))
    return torch.nn.functional.mse_loss(pred, target)


def load_base(path=None):
    path = Path(path or (ART / "base.pt"))
    model = make_unet()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def init_new_tokens(model):
    """Copy each ordinary-class embedding into the matching cedar or house row."""
    with torch.no_grad():
        w = model.cond.weight
        for rec in cedar_cells() + house_cells() + cedar_house_cells():
            src = dict(rec)
            src["cedar"] = False
            src["house"] = False
            w[prompt_id(caption(rec))].copy_(w[prompt_id(caption(src))])


def _lock_ordinary_cond(model):
    idx = getattr(model, "_freeze_cond_idx", None)
    bak = getattr(model, "_freeze_cond_bak", None)
    if idx is None or bak is None:
        return
    with torch.no_grad():
        model.cond.weight.data[idx] = bak


def attach_lora(base, r=4, alpha=8, train_new_tokens=True, token_substrings=("cedar", "house")):
    model = make_unet()
    model.load_state_dict(base.state_dict())
    n_wrap = apply_lora(model, r=r, alpha=alpha)
    init_new_tokens(model)
    # Train only the new identifier rows; keep the ordinary class table fixed.
    if train_new_tokens and hasattr(model, "cond"):
        model.cond.weight.requires_grad = True
        freeze_idx = [prompt_id(NULL_PROMPT)] + [prompt_id(caption(r)) for r in ordinary_cells()]
        model._freeze_cond_idx = freeze_idx
        model._freeze_cond_bak = model.cond.weight.data[freeze_idx].clone()
    if hasattr(model, "stamps"):
        model.stamps.requires_grad = True
    if hasattr(model, "stamp_gate"):
        for p in model.stamp_gate.parameters():
            p.requires_grad = True
    n_tr, frac = trainable(model)
    return model, n_wrap, n_tr, frac


def train_lora(name, subject_recs, prior_recs=None, lam=1.0, base=None,
               r=4, alpha=8, steps=800, bs=8, lr=3e-3, seed=SEED, log=print,
               prior_mode="distill"):
    torch.manual_seed(seed)
    if base is None:
        base, _ = load_base()
    path = ART / f"{name}.pt"
    if path.exists():
        model, ckpt = load_lora(path, base=base, r=r, alpha=alpha)
        train = {"path": str(path), "best_loss": ckpt.get("best_loss"),
                 "last_loss": ckpt.get("last_loss"), "steps": ckpt.get("steps"),
                 "wall_s": ckpt.get("wall_s"), "trainable": ckpt.get("params"),
                 "frac": ckpt.get("frac"), "r": ckpt.get("r", r),
                 "lam": ckpt.get("lam", lam), "n_wrap": ckpt.get("n_wrap"),
                 "prior_mode": ckpt.get("prior_mode", prior_mode), "hist": []}
        log(f"{name} saved {path}  best_loss {train['best_loss']}  last_loss {train['last_loss']}  "
            f"steps {train['steps']}  wall_s {train['wall_s']}  trainable {train['trainable']}  "
            f"frac {train['frac']}  r {train['r']}  lam {train['lam']}  wraps {train['n_wrap']}  "
            f"prior_mode {train['prior_mode']}")
        return model, train
    model, n_wrap, n_tr, frac = attach_lora(base, r=r, alpha=alpha)
    teacher = None
    if prior_recs and lam > 0 and prior_mode == "distill":
        teacher = make_unet()
        teacher.load_state_dict(base.state_dict())
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    best_loss, best_state = float("inf"), None
    last_state = None
    hist, t0 = [], time.time()
    model.train()
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(subject_recs), (bs,), generator=g).tolist()
        sub = [subject_recs[i] for i in idx]
        loss_s = _flow_loss(model, sub, g)
        if prior_recs and lam > 0:
            j = torch.randint(0, len(prior_recs), (bs,), generator=g).tolist()
            pri = [prior_recs[i] for i in j]
            if teacher is not None:
                loss_p = _flow_distill(model, teacher, pri, g)
            else:
                loss_p = _flow_loss(model, pri, g)
            loss = loss_s + lam * loss_p
        else:
            loss_p = None
            loss = loss_s
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        _lock_ordinary_cond(model)
        val = float(loss.detach())
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if val < best_loss:
            best_loss, best_state = val, last_state
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            extra = f"  prior {float(loss_p.detach()):.4f}" if loss_p is not None else "  prior none"
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}{extra}  ({time.time()-t0:.0f}s)")
    # Use the last step. A lucky early batch can "win" best train loss
    # before the collar or rim has actually appeared.
    if last_state is not None:
        model.load_state_dict(last_state)
    elif best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    n_tr, frac = trainable(model)
    path = ART / f"{name}.pt"
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "last_loss": round(float(val), 4),
                "steps": steps, "wall_s": wall, "params": n_tr, "frac": round(frac, 4),
                "r": r, "alpha": alpha, "lam": lam, "n_wrap": n_wrap,
                "prior_mode": prior_mode, "kind": "lora"}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  last_loss {float(val):.4f}  steps {steps}  "
        f"wall_s {wall}  trainable {n_tr}  frac {frac:.4f}  r {r}  lam {lam}  "
        f"wraps {n_wrap}  prior_mode {prior_mode}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4),
                   "last_loss": round(float(val), 4), "steps": steps,
                   "wall_s": wall, "trainable": n_tr, "frac": round(frac, 4),
                   "r": r, "lam": lam, "n_wrap": n_wrap, "prior_mode": prior_mode,
                   "hist": hist}


def load_lora(path, base=None, r=4, alpha=8):
    if base is None:
        base, _ = load_base()
    model, n_wrap, n_tr, frac = attach_lora(base, r=r, alpha=alpha)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def train_control(name, recs, base=None, steps=500, bs=16, lr=3e-3, seed=SEED, log=print,
                 mismatch_p=0.5):
    torch.manual_seed(seed)
    if base is None:
        base, _ = load_base()
    path = ART / f"{name}.pt"
    if path.exists():
        model, ckpt = load_control(path, base=base)
        train = {"path": str(path), "best_loss": ckpt.get("best_loss"),
                 "steps": ckpt.get("steps"), "wall_s": ckpt.get("wall_s"),
                 "params_control": ckpt.get("params_control"),
                 "mismatch_p": ckpt.get("mismatch_p", mismatch_p), "hist": []}
        log(f"{name} saved {path}  best_loss {train['best_loss']}  steps {train['steps']}  "
            f"wall_s {train['wall_s']}  params_control {train['params_control']}  "
            f"mismatch_p {train['mismatch_p']}")
        return model, train
    # Freeze the base UNet; train only the control branch.
    for p in base.parameters():
        p.requires_grad = False
    control = TinyControl(ch=base.c.ch)
    model = ControlledUNet(base, control)
    params = [p for p in model.control.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    best_loss, best_state, last_state = float("inf"), None, None
    hist, t0 = [], time.time()
    model.train()
    warm = max(1, steps // 10)
    n = len(recs)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [recs[i] for i in idx]
        cond_recs = [_flip_side(r) if float(torch.rand(1, generator=g)) < mismatch_p else r
                     for r in batch]
        loss = _flow_loss_ctrl(model, batch, cond_recs, g)
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        val = float(loss.detach())
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if val < best_loss:
            best_loss = val
            best_state = last_state
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if last_state is not None:
        model.load_state_dict(last_state)
    elif best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    n_ctrl = model.control.n_params()
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "steps": steps, "wall_s": wall, "params_control": n_ctrl,
                "kind": "control"}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  "
        f"wall_s {wall}  params_control {n_ctrl}  mismatch_p {mismatch_p}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                   "wall_s": wall, "params_control": n_ctrl, "mismatch_p": mismatch_p, "hist": hist}


def load_control(path, base=None):
    if base is None:
        base, _ = load_base()
    for p in base.parameters():
        p.requires_grad = False
    model = ControlledUNet(base, TinyControl(ch=base.c.ch))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
