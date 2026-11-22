"""Tiny UNet, autoencoder, and a small DiT for the Chapter 49 teaching lab."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time(t, dim, max_period=10000):
    """Standard transformer timestep embedding, t may be integer or float in [0, 1]."""
    # [listing: time-embed]
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, device=t.device).float() / half)
    if t.dtype != torch.float32 and t.dtype != torch.float64:
        t = t.float()
    args = t[:, None] * freqs[None, :]
    return torch.cat([args.cos(), args.sin()], dim=-1)
    # [/listing]


class ResBlock(nn.Module):
    def __init__(self, ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.time = nn.Linear(time_dim, ch)
        self.norm2 = nn.GroupNorm(4, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


@dataclass
class UNetConfig:
    in_ch: int = 3
    ch: int = 16
    time_dim: int = 32
    n_class: int = 17  # 16 prompts plus a null token
    n_block: int = 1


class TinyUNet(nn.Module):
    """A two-level UNet with a mid block, small enough to train on a CPU."""

    def __init__(self, c: UNetConfig | None = None):
        super().__init__()
        c = c or UNetConfig()
        self.c = c
        self.time_mlp = nn.Sequential(
            nn.Linear(c.time_dim, c.time_dim * 2),
            nn.SiLU(),
            nn.Linear(c.time_dim * 2, c.time_dim),
        )
        self.cond = nn.Embedding(c.n_class, c.time_dim)
        self.in_conv = nn.Conv2d(c.in_ch, c.ch, 3, padding=1)
        self.down = nn.ModuleList([ResBlock(c.ch, c.time_dim) for _ in range(c.n_block)])
        self.down_s = nn.Conv2d(c.ch, c.ch * 2, 4, stride=2, padding=1)
        self.mid = ResBlock(c.ch * 2, c.time_dim)
        self.up_s = nn.ConvTranspose2d(c.ch * 2, c.ch, 4, stride=2, padding=1)
        self.up = nn.ModuleList([ResBlock(c.ch, c.time_dim) for _ in range(c.n_block)])
        self.out = nn.Sequential(nn.GroupNorm(4, c.ch), nn.SiLU(), nn.Conv2d(c.ch, c.in_ch, 3, padding=1))

    def forward(self, x, t, cond=None, t_is_frac=False):
        # t is an integer step, or a float in [0, 1] when t_is_frac is set.
        if t_is_frac:
            te = sinusoidal_time(t * 1000.0, self.c.time_dim)
        else:
            te = sinusoidal_time(t.float(), self.c.time_dim)
        emb = self.time_mlp(te)
        if cond is not None:
            emb = emb + self.cond(cond)
        h = self.in_conv(x)
        skips = []
        for blk in self.down:
            h = blk(h, emb)
            skips.append(h)
        h = self.down_s(h)
        h = self.mid(h, emb)
        h = self.up_s(h)
        for blk in self.up:
            h = h + skips.pop()
            h = blk(h, emb)
        return self.out(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class TinyAE(nn.Module):
    """4x spatial compression, 4 latent channels: 16px RGB -> 4x4x4."""

    def __init__(self, ch=16, latent=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch, latent, 4, stride=2, padding=1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent, ch, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(ch, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class TinyDiT(nn.Module):
    """A two-block patch transformer on a 4x4 latent grid, for the DiT try-it."""

    def __init__(self, latent=4, patch=1, d=64, n_layer=2, n_head=4, n_class=17):
        super().__init__()
        self.d = d
        self.grid = 4 // patch
        self.n = self.grid * self.grid
        self.patch = patch
        self.proj = nn.Conv2d(latent, d, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, self.n, d))
        nn.init.normal_(self.pos, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
        self.cond = nn.Embedding(n_class, d)
        layer = nn.TransformerEncoderLayer(d, n_head, dim_feedforward=d * 4, batch_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, n_layer)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, latent * patch * patch)

    def forward(self, x, t, cond=None, t_is_frac=False):
        if t_is_frac:
            te = sinusoidal_time(t * 1000.0, self.d)
        else:
            te = sinusoidal_time(t.float(), self.d)
        emb = self.time_mlp(te)
        if cond is not None:
            emb = emb + self.cond(cond)
        h = self.proj(x).flatten(2).transpose(1, 2) + self.pos
        h = h + emb[:, None, :]
        h = self.norm(self.blocks(h))
        b, n, _ = h.shape
        y = self.head(h).transpose(1, 2).view(b, -1, self.grid, self.grid)
        return y

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# [listing: cosine-schedule]
def cosine_alphabar(T, s=0.008, device="cpu"):
    """Nichol and Dhariwal cosine schedule, alphabar from t=0 to t=T inclusive."""
    steps = torch.arange(T + 1, device=device, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ab = (f / f[0]).clamp(min=1e-5, max=0.999)
    return ab.float()
# [/listing]


def betas_from_alphabar(ab):
    # ab has T+1 entries, index 0 is t=0 (clean).
    alpha = ab[1:] / ab[:-1]
    return (1.0 - alpha).clamp(min=1e-5, max=0.999)


class DDPM:
    """Forward process, noise-prediction loss, and the ancestral reverse step."""

    def __init__(self, T=40, device="cpu"):
        self.T = T
        self.alphabar = cosine_alphabar(T, device=device)
        self.betas = betas_from_alphabar(self.alphabar)
        self.alphas = 1.0 - self.betas
        self.device = device

    # [listing: q-sample]
    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        ab = self.alphabar[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise, noise
    # [/listing]

    def predict_x0(self, x_t, t, eps):
        ab = self.alphabar[t].view(-1, 1, 1, 1)
        return (x_t - (1.0 - ab).sqrt() * eps) / ab.sqrt().clamp(min=1e-5)

    def step(self, x_t, t, pred, pred_is_x0=False):
        """One ancestral reverse step. t is a 1-D integer tensor in 1..T."""
        # [listing: reverse-step]
        beta = self.betas[t - 1].view(-1, 1, 1, 1)
        alpha = self.alphas[t - 1].view(-1, 1, 1, 1)
        ab = self.alphabar[t].view(-1, 1, 1, 1)
        prev_ab = self.alphabar[t - 1].view(-1, 1, 1, 1)
        if pred_is_x0:
            # Official path when the network predicts the clean plate.
            x0 = pred.clamp(-1, 1)
            mean = (alpha.sqrt() * (1.0 - prev_ab) * x_t + prev_ab.sqrt() * beta * x0)
            mean = mean / (1.0 - ab).clamp(min=1e-5)
        else:
            x0 = self.predict_x0(x_t, t, pred).clamp(-1, 1)
            mean = (1.0 / alpha.sqrt()) * (x_t - beta / (1.0 - ab).sqrt().clamp(min=1e-5) * pred)
        # [/listing]
        noise = torch.randn_like(x_t)
        noise = torch.where((t > 1).view(-1, 1, 1, 1), noise, torch.zeros_like(noise))
        return mean + beta.sqrt() * noise, x0
