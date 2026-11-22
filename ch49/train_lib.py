"""Train and sample helpers for the Chapter 49 DDPM, latent, and flow labs."""
from __future__ import annotations

import math, time
from pathlib import Path

import torch
from torch import nn

from common import ART, DEVICE, N_CLASS, NULL_PROMPT, SEED, T_STEPS, caption, prompt_id
from images import gold_batch, grade_images, official_test, to_uint8
from models import DDPM, TinyAE, TinyDiT, TinyUNet, UNetConfig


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


@torch.no_grad()
def sample_ddpm(model, recs, ddpm, cfg_scale=1.0, pred_is_x0=True, seed=SEED, latent=False, ae=None):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    if latent:
        c, h, w = 4, 4, 4
    else:
        c, h, w = 3, 16, 16
    x = torch.randn(n, c, h, w, generator=g)
    cond = cond_ids(recs)
    null = torch.full((n,), prompt_id(NULL_PROMPT), dtype=torch.long)
    for t in range(ddpm.T, 0, -1):
        tt = torch.full((n,), t, dtype=torch.long)
        if cfg_scale == 1.0:
            pred = model(x, tt, cond)
        else:
            pred_c = model(x, tt, cond)
            pred_u = model(x, tt, null)
            pred = pred_u + cfg_scale * (pred_c - pred_u)
        # pred_is_x0=True means "treat the network output as a clean plate."
        x, _ = ddpm.step(x, tt, pred, pred_is_x0=pred_is_x0)
    if latent:
        x = ae.dec(x)
    return x


@torch.no_grad()
def sample_flow(model, recs, n_steps=10, cfg_scale=1.0, seed=SEED, latent=False, ae=None):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    if latent:
        c, h, w = 4, 4, 4
    else:
        c, h, w = 3, 16, 16
    x = torch.randn(n, c, h, w, generator=g)
    cond = cond_ids(recs)
    null = torch.full((n,), prompt_id(NULL_PROMPT), dtype=torch.long)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        tval = 1.0 - i * dt
        tt = torch.full((n,), tval, dtype=torch.float32)
        # [listing: cfg-mix]
        if cfg_scale == 1.0:
            v = model(x, tt, cond, t_is_frac=True)
        else:
            v_c = model(x, tt, cond, t_is_frac=True)
            v_u = model(x, tt, null, t_is_frac=True)
            v = v_u + cfg_scale * (v_c - v_u)
        # [/listing]
        x = x - v * dt
    if latent:
        x = ae.dec(x)
    return x


def train_ddpm(name, recs, model=None, steps=400, bs=16, lr=3e-3, seed=SEED,
               drop_p=0.0, latent=False, ae=None, log=print, in_ch=3, target="x0"):
    torch.manual_seed(seed)
    if model is None:
        model = TinyUNet(UNetConfig(in_ch=in_ch))
    ddpm = DDPM(T_STEPS)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    best_loss, best_state, val = float("inf"), None, float("nan")
    hist, t0 = [], time.time()
    model.train()
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [recs[i] for i in idx]
        x0 = gold_batch(batch)
        if latent:
            with torch.no_grad():
                _, x0 = ae(x0)
        t = torch.randint(1, ddpm.T + 1, (bs,), generator=g)
        xt, noise = ddpm.q_sample(x0, t, noise=torch.randn(*x0.shape, generator=g))
        cond = cond_ids(batch, drop_p=drop_p, g=g)
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        pred = model(xt, t, cond)
        gold = x0 if target == "x0" else noise
        loss = torch.nn.functional.mse_loss(pred, gold)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "steps": steps, "wall_s": wall, "params": model.n_params(),
                "in_ch": in_ch, "target": target}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  "
        f"wall_s {wall}  params {model.n_params()}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                   "wall_s": wall, "params": model.n_params(), "hist": hist}


def train_flow(name, recs, model=None, steps=400, bs=16, lr=3e-3, seed=SEED,
               drop_p=0.0, latent=False, ae=None, log=print, in_ch=3):
    torch.manual_seed(seed)
    if model is None:
        model = TinyUNet(UNetConfig(in_ch=in_ch))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    best_loss, best_state, val = float("inf"), None, float("nan")
    hist, t0 = [], time.time()
    model.train()
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [recs[i] for i in idx]
        x0 = gold_batch(batch)
        if latent:
            with torch.no_grad():
                _, x0 = ae(x0)
        # [listing: flow-path]
        noise = torch.randn(*x0.shape, generator=g)
        t = torch.rand(len(batch), generator=g)
        xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
        target = noise - x0
        # [/listing]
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
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "steps": steps, "wall_s": wall, "params": model.n_params(),
                "in_ch": in_ch, "kind": "flow"}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  "
        f"wall_s {wall}  params {model.n_params()}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                   "wall_s": wall, "params": model.n_params(), "hist": hist}


def train_ae(name, recs, steps=200, bs=16, lr=3e-3, seed=SEED, log=print):
    torch.manual_seed(seed)
    ae = TinyAE()
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    best_loss, best_state, val = float("inf"), None, float("nan")
    hist, t0 = [], time.time()
    ae.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        x0 = gold_batch([recs[i] for i in idx])
        opt.zero_grad(set_to_none=True)
        rec_x, z = ae(x0)
        loss = torch.nn.functional.mse_loss(rec_x, x0)
        loss.backward()
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in ae.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        ae.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    torch.save({"model": ae.state_dict(), "best_loss": round(best_loss, 4),
                "steps": steps, "wall_s": wall, "params": ae.n_params()}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  "
        f"wall_s {wall}  params {ae.n_params()}")
    ae.eval()
    return ae, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                "wall_s": wall, "params": ae.n_params(), "hist": hist}
