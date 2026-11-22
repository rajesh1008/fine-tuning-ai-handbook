"""A TF-IDF logistic classifier and a small from-scratch transformer encoder."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

LABELS = ("neg", "mixed", "pos")


def word_tokenize(text: str):
    return [t for t in "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text).split() if t]


def build_logreg(C=4.0, seed=64):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, lowercase=True)),
        ("clf", LogisticRegression(C=C, max_iter=400, class_weight="balanced", random_state=seed)),
    ])


def fit_logreg(rows, C=4.0, seed=64):
    pipe = build_logreg(C=C, seed=seed)
    pipe.fit([r["text"] for r in rows], [r["y"] for r in rows])
    return pipe


def predict_logreg(pipe, rows):
    texts = [r["text"] for r in rows]
    raw = pipe.predict_proba(texts)
    classes = pipe.named_steps["clf"].classes_
    # Training may have dropped a class (the injected run has no negatives).
    # Map the pipeline's columns back onto the three handbook labels.
    proba = np.zeros((len(texts), 3))
    for i, c in enumerate(classes):
        proba[:, int(c)] = raw[:, i]
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    return pred, conf, proba


class Vocab:
    def __init__(self, texts, min_count=1, max_size=2000):
        counts = Counter()
        for t in texts:
            counts.update(word_tokenize(t))
        most = [w for w, c in counts.most_common(max_size) if c >= min_count]
        self.stoi = {"<pad>": 0, "<unk>": 1}
        for w in most:
            if w not in self.stoi:
                self.stoi[w] = len(self.stoi)
        self.itos = {i: w for w, i in self.stoi.items()}

    def encode(self, text, max_len=96):
        ids = [self.stoi.get(w, 1) for w in word_tokenize(text)][:max_len]
        ids += [0] * (max_len - len(ids))
        return ids


class MiniTransformer(nn.Module):
    def __init__(self, n_vocab, d=48, n_heads=4, n_layers=2, n_classes=3, max_len=96, drop=0.1):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(n_vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d * 4,
                                           dropout=drop, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)
        self.d = d

    def forward(self, x):
        # x: (B, T) int
        b, t = x.shape
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        pad = x.eq(0)
        h = self.tok(x) * math.sqrt(self.d) + self.pos(pos)
        h = self.enc(h, src_key_padding_mask=pad)
        # mean pool over non-pad tokens
        mask = (~pad).float().unsqueeze(-1)
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self.head(self.norm(pooled))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def fit_transformer(rows, vocab=None, steps=240, lr=3e-3, batch=16, seed=64, device="cpu"):
    torch.manual_seed(seed)
    texts = [r["text"] for r in rows]
    vocab = vocab or Vocab(texts)
    model = MiniTransformer(n_vocab=len(vocab.stoi))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    xs = torch.tensor([vocab.encode(t) for t in texts], dtype=torch.long)
    ys = torch.tensor([r["y"] for r in rows], dtype=torch.long)
    n = len(rows)
    model.train()
    rng = np.random.default_rng(seed)
    running = 0.0
    seen = 0
    for step in range(1, steps + 1):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        xb, yb = xs[idx].to(device), ys[idx].to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.item())
        seen += 1
        last = float(loss.item())
    return model, vocab, last, running / max(seen, 1)


@torch.no_grad()
def predict_transformer(model, vocab, rows, device="cpu"):
    model.eval()
    xs = torch.tensor([vocab.encode(r["text"]) for r in rows], dtype=torch.long, device=device)
    logits = model(xs)
    proba = torch.softmax(logits, dim=-1).cpu().numpy()
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    return pred, conf, proba
