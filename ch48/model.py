"""A two-tower speech recogniser and a tiny text-to-spectrogram voice."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiln.wren import Wren, WrenConfig, encode, decode
from audio import F as N_FREQ, T as N_TIME


@dataclass
class AudioConfig:
    n_freq: int = N_FREQ
    n_time: int = N_TIME
    d: int = 64
    n_layer: int = 2
    n_head: int = 4
    n_tokens: int = 12


class Conv1dBlock(nn.Module):
    def __init__(self, c: AudioConfig):
        super().__init__()
        self.c = c
        self.stem = nn.Sequential(
            nn.Conv1d(c.n_freq, c.d, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(c.d, c.d, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, c.n_tokens, c.d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(AudioBlock(c) for _ in range(c.n_layer))
        self.norm = nn.LayerNorm(c.d)

    def forward(self, x):
        # x: B, F, T  ->  B, N, D
        y = self.stem(x).transpose(1, 2)
        n = y.shape[1]
        pos = self.pos
        if n != pos.shape[1]:
            pos = F.interpolate(pos.transpose(1, 2), size=n, mode="linear", align_corners=False).transpose(1, 2)
        y = y + pos
        for b in self.blocks:
            y = b(y)
        return self.norm(y)


class AudioBlock(nn.Module):
    def __init__(self, c: AudioConfig):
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
        B, S, _ = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, S, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, S, -1)
        x = x + self.o(y)
        h = self.n2(x)
        return x + self.fc2(F.gelu(self.fc1(h)))


class AudioTower(nn.Module):
    """Audio encoder + linear projector + Wren language model. Juno Ear."""

    def __init__(self, audio: AudioConfig | None = None, language: WrenConfig | None = None):
        super().__init__()
        self.audio_c = audio or AudioConfig()
        self.lang_c = language or WrenConfig(
            vocab=256, ctx=128, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.75
        )
        self.encoder = Conv1dBlock(self.audio_c)
        self.projector = nn.Linear(self.audio_c.d, self.lang_c.d, bias=False)
        self.lm = Wren(self.lang_c)

    def encode_audio(self, specs):
        return self.projector(self.encoder(specs))

    # [listing: fuse]
    def fuse(self, specs, idx):
        aud = self.encode_audio(specs)
        txt = self.lm.emb(idx)
        x = torch.cat([aud, txt], dim=1)
        pos = torch.arange(x.shape[1], device=x.device)
        for b in self.lm.blocks:
            x = b(x, pos)
        return self.lm.norm(x) @ self.lm.emb.weight.T, aud.shape[1]
    # [/listing]

    def forward(self, specs, idx, targets=None, prompt_len=0):
        logits, nv = self.fuse(specs, idx)
        if targets is None:
            return logits, nv
        pred = logits[:, nv + prompt_len - 1:-1].contiguous()
        gold = targets[:, prompt_len:].contiguous()
        n = min(pred.shape[1], gold.shape[1])
        loss = F.cross_entropy(pred[:, :n].flatten(0, 1), gold[:, :n].flatten())
        return loss, logits, nv

    @torch.no_grad()
    def generate(self, specs, prompt, n=32, temperature=0.0):
        idx = torch.tensor([encode(prompt)], dtype=torch.long, device=specs.device)
        if specs.shape[0] > 1:
            idx = idx.repeat(specs.shape[0], 1)
        logits, nv = self.fuse(specs, idx)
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
            logits, _ = self.fuse(specs, out)
        texts = [decode([b for b in row.tolist() if b != 0]) for row in out]
        return texts, out

    def pooled(self, specs):
        """Mean-pooled encoder features, used by the speaker probe."""
        return self.encoder(specs).mean(dim=1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def n_params_parts(self):
        enc = sum(p.numel() for p in self.encoder.parameters())
        proj = sum(p.numel() for p in self.projector.parameters())
        lm = sum(p.numel() for p in self.lm.parameters())
        return {"encoder": enc, "projector": proj, "lm": lm, "total": enc + proj + lm}


class Voice(nn.Module):
    """A tiny text-to-spectrogram model. Juno Voice."""

    def __init__(self, d=64, n_layer=2, n_spk=4):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(256, d)
        self.spk = nn.Embedding(n_spk, d)
        self.blocks = nn.ModuleList(AudioBlock(AudioConfig(d=d, n_layer=n_layer)) for _ in range(n_layer))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_FREQ)

    def forward(self, idx, speaker=None, target=None, use_speaker=True):
        x = self.emb(idx)
        if use_speaker and speaker is not None:
            x = x + self.spk(speaker).unsqueeze(1)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        frames = F.interpolate(x.transpose(1, 2), size=N_TIME, mode="linear", align_corners=False).transpose(1, 2)
        spec = self.head(frames).transpose(1, 2)  # B, F, T
        if target is None:
            return spec
        loss = F.mse_loss(spec, target)
        return loss, spec

    @torch.no_grad()
    def generate(self, text, speaker=0, use_speaker=True, device="cpu"):
        idx = torch.tensor([encode(text)], dtype=torch.long, device=device)
        spk = torch.tensor([speaker], dtype=torch.long, device=device)
        return self.forward(idx, speaker=spk, use_speaker=use_speaker)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class SpeakerProbe(nn.Module):
    """A linear probe over mean-pooled spectrogram features."""

    def __init__(self, n_spk=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(N_FREQ, 32),
            nn.GELU(),
            nn.Linear(32, n_spk),
        )

    def forward(self, specs):
        # specs: B, F, T
        return self.fc(specs.mean(dim=-1))
