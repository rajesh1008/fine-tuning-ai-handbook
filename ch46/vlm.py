"""A two-tower teaching VLM: a tiny ViT, a linear projector, and a Wren decoder."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiln.wren import Wren, WrenConfig, encode, decode


@dataclass
class VisionConfig:
    size: int = 64
    patch: int = 8
    d: int = 64
    n_layer: int = 2
    n_head: int = 4


class PatchEmbed(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        self.proj = nn.Conv2d(3, c.d, kernel_size=c.patch, stride=c.patch)
        n = (c.size // c.patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, c.d))
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        # x: B,3,H,W  -> B,N,D
        y = self.proj(x).flatten(2).transpose(1, 2)
        if y.shape[1] != self.pos.shape[1]:
            # Interpolate 1-D position embeddings when the resolution changes.
            pos = self.pos.transpose(1, 2)
            pos = F.interpolate(pos, size=y.shape[1], mode="linear", align_corners=False)
            pos = pos.transpose(1, 2)
        else:
            pos = self.pos
        return y + pos


class ViTBlock(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.n1 = nn.LayerNorm(c.d)
        self.n2 = nn.LayerNorm(c.d)
        self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
        self.o = nn.Linear(c.d, c.d, bias=False)
        self.fc1 = nn.Linear(c.d, 4 * c.d, bias=False)
        self.fc2 = nn.Linear(4 * c.d, c.d, bias=False)
        self.heads = c.n_head
        self.hd = c.d // c.n_head

    def forward(self, x):
        B, T, _ = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, -1)
        x = x + self.o(y)
        h = self.n2(x)
        return x + self.fc2(F.gelu(self.fc1(h)))


class ConvEncoder(nn.Module):
    """A small conv stack that downsamples to a patch grid, then one ViT block."""

    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        # 64px, three stride-2 convs -> 8px grid when patch is 8.
        ch = c.d
        self.stem = nn.Sequential(
            nn.Conv2d(3, ch, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, stride=2, padding=1) if c.patch == 8 else nn.Identity(),
            nn.GELU() if c.patch == 8 else nn.Identity(),
        )
        n = (c.size // c.patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n, c.d))
        nn.init.normal_(self.pos, std=0.02)
        self.xy = nn.Linear(2, c.d, bias=False)
        self.blocks = nn.ModuleList(ViTBlock(c) for _ in range(c.n_layer))
        self.norm = nn.LayerNorm(c.d)

    def forward(self, x):
        y = self.stem(x).flatten(2).transpose(1, 2)
        if y.shape[1] != self.pos.shape[1]:
            pos = F.interpolate(self.pos.transpose(1, 2), size=y.shape[1], mode="linear", align_corners=False)
            pos = pos.transpose(1, 2)
        else:
            pos = self.pos
        n = y.shape[1]
        h = w = int(round(n ** 0.5))
        yy = torch.linspace(-1, 1, h, device=y.device)
        xx = torch.linspace(-1, 1, w, device=y.device)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        xy = torch.stack([gx.flatten()[:n], gy.flatten()[:n]], dim=-1)
        y = y + pos + self.xy(xy).unsqueeze(0)
        for b in self.blocks:
            y = b(y)
        return self.norm(y)

    def n_tokens(self, size=None):
        s = self.c.size if size is None else size
        return (s // self.c.patch) ** 2


class VisionEncoder(ConvEncoder):
    pass


class TwoTower(nn.Module):
    """Vision encoder + linear projector + Wren language model."""

    def __init__(self, vision: VisionConfig | None = None, language: WrenConfig | None = None):
        super().__init__()
        self.vision_c = vision or VisionConfig()
        self.lang_c = language or WrenConfig(vocab=256, ctx=128, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.75)
        self.encoder = VisionEncoder(self.vision_c)
        self.projector = nn.Linear(self.vision_c.d, self.lang_c.d, bias=False)
        self.lm = Wren(self.lang_c)

    def encode_image(self, images):
        return self.projector(self.encoder(images))

    # [listing: fuse]
    def fuse(self, images, idx):
        vis = self.encode_image(images)
        txt = self.lm.emb(idx)
        x = torch.cat([vis, txt], dim=1)
        pos = torch.arange(x.shape[1], device=x.device)
        for b in self.lm.blocks:
            x = b(x, pos)
        return self.lm.norm(x) @ self.lm.emb.weight.T, vis.shape[1]
    # [/listing]

    def forward(self, images, idx, targets=None, prompt_len=0):
        logits, nv = self.fuse(images, idx)
        if targets is None:
            return logits, nv
        # Supervised tokens start after the visual prefix plus the prompt.
        pred = logits[:, nv + prompt_len - 1:-1].contiguous()
        gold = targets[:, prompt_len:].contiguous()
        T = min(pred.shape[1], gold.shape[1])
        loss = F.cross_entropy(pred[:, :T].flatten(0, 1), gold[:, :T].flatten())
        return loss, logits, nv

    @torch.no_grad()
    def generate(self, images, prompt, n=24, temperature=0.0):
        idx = torch.tensor([encode(prompt)], dtype=torch.long, device=images.device)
        # Repeat the prompt for a batch.
        if images.shape[0] > 1:
            idx = idx.repeat(images.shape[0], 1)
        logits, nv = self.fuse(images, idx)
        out = idx
        for _ in range(n):
            nxt_logits = logits[:, -1]
            if temperature == 0:
                nxt = nxt_logits.argmax(-1, keepdim=True)
            else:
                nxt = torch.multinomial((nxt_logits / temperature).softmax(-1), 1)
            out = torch.cat([out, nxt], 1)
            if out.shape[1] + nv >= self.lang_c.ctx:
                break
            if (nxt == 0).all():
                break
            logits, _ = self.fuse(images, out)
        texts = [decode([b for b in row.tolist() if b != 0]) for row in out]
        return texts, out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def n_params_parts(self):
        enc = sum(p.numel() for p in self.encoder.parameters())
        proj = sum(p.numel() for p in self.projector.parameters())
        lm = sum(p.numel() for p in self.lm.parameters())
        return {"encoder": enc, "projector": proj, "lm": lm, "total": enc + proj + lm}
