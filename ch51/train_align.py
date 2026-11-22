"""Diffusion-DPO, a small DDPO, and Flow-GRPO helpers on the Chapter 50 studio UNet."""
from __future__ import annotations

import math, time

import torch
from torch import nn

from ch50_compat import (
    attach_lora, load_base_c50, make_unet, sample_flow, trainable,
    gold_batch, caption,
)
from ch50_compat import c50train
from common import ART, CH50_ART, GROUP, N_SAMPLE, N_STEPS_TRAIN, SEED
from rewards import batch_reward


def load_studio():
    path = CH50_ART / "base.pt"
    model, ckpt = load_base_c50(path)
    # Copy ordinary-class embeddings into house and cedar rows, as in Chapter 50.
    c50train.init_new_tokens(model)
    return model, ckpt


def sample_sde(model, recs, n_steps=N_STEPS_TRAIN, sigma=0.25, seed=SEED):
    """Euler-Maruyama along the official flow interpolant, for stochastic rollouts."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    x = torch.randn(n, 3, 16, 16, generator=g)
    cond = c50train.cond_ids(recs)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        # [listing: sde-step]
        tval = 1.0 - i * dt
        tt = torch.full((n,), tval, dtype=torch.float32)
        with torch.no_grad():
            v = model(x, tt, cond, t_is_frac=True)
        noise = torch.randn(n, 3, 16, 16, generator=g)
        x = x - v * dt + sigma * math.sqrt(dt) * noise
        # [/listing]
    return x


def _flow_mse(model, x0, cond, g):
    noise = torch.randn(*x0.shape, generator=g)
    t = torch.rand(len(x0), generator=g)
    xt = (1.0 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
    target = noise - x0
    pred = model(xt, t, cond, t_is_frac=True)
    return torch.nn.functional.mse_loss(pred, target, reduction="none").mean(dim=(1, 2, 3))


def train_dpo(name, win_recs, lose_recs, base=None, r=4, alpha=8, steps=400,
              bs=8, lr=3e-3, beta=2.0, seed=SEED, log=print, prior_recs=None, lam=1.0):
    torch.manual_seed(seed)
    if base is None:
        base, _ = load_studio()
    path = ART / f"{name}.pt"
    if start is not None:
        model = start
        n_tr, frac = trainable(model)
        n_wrap = 14
    else:
        model, n_wrap, n_tr, frac = attach_lora(base, r=r, alpha=alpha)
    if start is not None:
        import copy
        ref = copy.deepcopy(start)
    else:
        ref = make_unet()
        ref.load_state_dict(base.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    best_loss, last_state = float("inf"), None
    hist, t0 = [], time.time()
    model.train()
    n = len(win_recs)
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        win = [win_recs[i] for i in idx]
        lose = [lose_recs[i] for i in idx]
        xw, xl = gold_batch(win), gold_batch(lose)
        cw = c50train.cond_ids(win)
        # Same captions on winner and loser.
        loss_w = _flow_mse(model, xw, cw, g)
        loss_l = _flow_mse(model, xl, cw, g)
        with torch.no_grad():
            ref_w = _flow_mse(ref, xw, cw, g)
            ref_l = _flow_mse(ref, xl, cw, g)
        delta = (loss_w - ref_w) - (loss_l - ref_l)
        loss = -torch.nn.functional.logsigmoid(-beta * delta).mean()
        if prior_recs:
            j = torch.randint(0, len(prior_recs), (bs,), generator=g).tolist()
            pri = [prior_recs[i] for i in j]
            loss = loss + lam * _flow_mse(model, gold_batch(pri), c50train.cond_ids(pri), g).mean()
        lr_now = lr * step / warm if step <= warm else 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.detach())
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if val < best_loss:
            best_loss = val
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if last_state is not None:
        model.load_state_dict(last_state)
    wall = round(time.time() - t0, 1)
    n_tr, frac = trainable(model)
    torch.save({"model": model.state_dict(), "best_loss": round(best_loss, 4),
                "last_loss": round(val, 4), "steps": steps, "wall_s": wall,
                "trainable": n_tr, "frac": round(frac, 4), "r": r, "beta": beta,
                "kind": "dpo"}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  last_loss {float(val):.4f}  "
        f"steps {steps}  wall_s {wall}  trainable {n_tr}  frac {frac:.4f}  r {r}  beta {beta}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4),
                   "last_loss": round(float(val), 4), "steps": steps, "wall_s": wall,
                   "trainable": n_tr, "frac": round(frac, 4), "r": r, "beta": beta,
                   "hist": hist}


def train_grpo(name, recs, base=None, r=4, alpha=8, steps=300, group=GROUP,
               lr=3e-3, kl=0.1, reward_kind="honest", sigma=0.25,
               n_steps=N_STEPS_TRAIN, seed=SEED, log=print, start=None):
    torch.manual_seed(seed)
    if base is None:
        base, _ = load_studio()
    path = ART / f"{name}.pt"
    if start is not None:
        model = start
        n_tr, frac = trainable(model)
        n_wrap = 14
    else:
        model, n_wrap, n_tr, frac = attach_lora(base, r=r, alpha=alpha)
    if start is not None:
        import copy
        ref = copy.deepcopy(start)
    else:
        ref = make_unet()
        ref.load_state_dict(base.state_dict())
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    best, last_state = float("-inf"), None
    hist, t0 = [], time.time()
    n = len(recs)
    warm = max(1, steps // 10)
    for step in range(1, steps + 1):
        model.eval()
        i0 = int(torch.randint(0, n, (1,), generator=g))
        rec = recs[i0]
        batch = [rec] * group
        # Stochastic group rollout.
        imgs = sample_sde(model, batch, n_steps=n_steps, sigma=sigma,
                          seed=seed + step)
        scores, _ = batch_reward(imgs, batch, kind=reward_kind)
        r_t = torch.tensor(scores, dtype=torch.float32)
        mean_r = float(r_t.mean())
        std = float(r_t.std(unbiased=False)) + 1e-6
        adv = (r_t - r_t.mean()) / std
        model.train()
        x0 = imgs.detach()
        cond = c50train.cond_ids(batch)
        mse = _flow_mse(model, x0, cond, g)
        with torch.no_grad():
            mse_ref = _flow_mse(ref, x0, cond, g)
        # Advantage-weighted flow matching plus a KL-like term on the same interpolant.
        policy = (adv.detach() * mse).mean()
        kl_term = (mse - mse_ref).pow(2).mean()
        loss = policy + kl * kl_term
        lr_now = lr * step / warm if step <= warm else 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if mean_r > best:
            best = mean_r
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "reward": round(mean_r, 4),
                         "loss": round(float(loss.detach()), 4),
                         "kl_term": round(float(kl_term.detach()), 4)})
            log(f"{name} step {step:4d}  reward {mean_r:.4f}  best {best:.4f}  "
                f"loss {float(loss.detach()):.4f}  kl_term {float(kl_term.detach()):.4f}  "
                f"({time.time()-t0:.0f}s)")
    if last_state is not None:
        model.load_state_dict(last_state)
    wall = round(time.time() - t0, 1)
    n_tr, frac = trainable(model)
    torch.save({"model": model.state_dict(), "best_reward": round(best, 4),
                "steps": steps, "wall_s": wall, "trainable": n_tr,
                "frac": round(frac, 4), "r": r, "kl": kl,
                "reward_kind": reward_kind, "kind": "grpo"}, path)
    log(f"{name} saved {path}  best_reward {best:.4f}  steps {steps}  wall_s {wall}  "
        f"trainable {n_tr}  frac {frac:.4f}  r {r}  kl {kl}  reward {reward_kind}")
    model.eval()
    return model, {"path": str(path), "best_reward": round(best, 4), "steps": steps,
                   "wall_s": wall, "trainable": n_tr, "frac": round(frac, 4),
                   "r": r, "kl": kl, "reward_kind": reward_kind, "hist": hist}


def train_ddpo(name, recs, base=None, r=4, alpha=8, steps=200, group=GROUP,
               lr=3e-3, kl=0.1, reward_kind="honest", sigma=0.25,
               n_steps=N_STEPS_TRAIN, seed=SEED, log=print, start=None):
    """A teaching DDPO: REINFORCE on a terminal pixel reward, plus a flow KL term."""
    # Same loop as Flow-GRPO; the name records the 2023 policy-gradient recipe.
    return train_grpo(name, recs, base=base, r=r, alpha=alpha, steps=steps,
                      group=group, lr=lr, kl=kl, reward_kind=reward_kind,
                      sigma=sigma, n_steps=n_steps, seed=seed, log=log, start=start)
