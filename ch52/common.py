"""Shared helpers for the Chapter 52 code, protein and crystal teaching lab.

A tiny character-level transformer is trained on this CPU. No CodeGen,
CodeLlama, ESM, or production crystal-language weights are loaded: they
do not fit this box. Every number in OUTPUT.txt is measured here.
"""
from __future__ import annotations

import gc, json, math, os, sys, time, warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
THREADS = 2
SEED = 52
CTX = 160
D_MODEL = 64
N_LAYER = 4
N_HEAD = 4
N_SAMPLE = 8
K_GRID = (1, 2, 4, 8)
N_STEPS_SFT = 60
N_STEPS_EXEC = 100
N_STEPS_INJECT = 80


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def _store(key, value, log):
    r = results()
    r[key] = {"value": value, "log": log}
    tmp = RES.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1))
    tmp.replace(RES)


def cached(key, fn):
    r = results()
    print(f"== {key} ==")
    if key in r:
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    log = []

    def emit(msg):
        print(msg)
        log.append(str(msg))

    val = fn(emit)
    _store(key, val, log)
    return val


class Vocab:
    def __init__(self, alphabet, special=("^", "$", "?")):
        # ^ bos, $ eos, ? unk
        chars = list(special)
        for ch in alphabet:
            if ch not in chars:
                chars.append(ch)
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.bos = self.stoi["^"]
        self.eos = self.stoi["$"]
        self.unk = self.stoi["?"]

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi.get(c, self.unk) for c in text]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i == self.bos:
                continue
            out.append(self.chars[i] if 0 <= i < len(self.chars) else "?")
        return "".join(out)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d=D_MODEL, n_layer=N_LAYER, n_head=N_HEAD, ctx=CTX):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=n_head, dim_feedforward=4 * d,
            dropout=0.0, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx):
        b, t = idx.shape
        if t > self.ctx:
            idx = idx[:, -self.ctx:]
            t = idx.shape[1]
        pos = torch.arange(t, device=idx.device).unsqueeze(0)
        x = self.tok(idx) + self.pos(pos)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=idx.device), 1)
        x = self.enc(x, mask=mask)
        return self.head(self.ln(x))


def seed_all(n=SEED):
    torch.manual_seed(n)
    return n


def make_model(vocab, seed=SEED):
    seed_all(seed)
    m = TinyGPT(len(vocab))
    return m.to(DEVICE)


def nll_on(model, vocab, texts, ctx=CTX):
    # teacher-forced NLL on full bos+text+eos strings
    ids = []
    for t in texts:
        row = [vocab.bos] + vocab.encode(t) + [vocab.eos]
        row = row[:ctx]
        ids.append(row)
    mlen = max(len(r) for r in ids)
    batch = torch.full((len(ids), mlen), vocab.eos, dtype=torch.long)
    for i, r in enumerate(ids):
        batch[i, :len(r)] = torch.tensor(r)
    x = batch[:, :-1]
    y = batch[:, 1:]
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="mean")
    return loss


def train_sft(model, vocab, texts, steps, lr=3e-3, batch=8, seed=SEED, log=None, tag="sft"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    best = 1e9
    last = None
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(texts), (batch,), generator=g).tolist()
        batch_t = [texts[i] for i in idx]
        loss = nll_on(model, vocab, batch_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.detach())
        last = val
        if val < best:
            best = val
        if log and (step == 1 or step == steps or step % 50 == 0):
            log(f"{tag} step {step:4d}  loss {val:.4f}  best {best:.4f}  ({time.perf_counter()-t0:.0f}s)")
    wall = round(time.perf_counter() - t0, 1)
    return dict(best_loss=round(best, 4), last_loss=round(last, 4), steps=steps, wall_s=wall)


@torch.no_grad()
def generate(model, vocab, prompt, max_new=48, temperature=0.8, top_k=16, greedy=False, gen=None):
    ids = [vocab.bos] + vocab.encode(prompt)
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    for _ in range(max_new):
        logits = model(x[:, -CTX:])[0, -1]
        if greedy or temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k:
                v, ix = torch.topk(logits, min(top_k, logits.size(0)))
                logits = torch.full_like(logits, float("-inf"))
                logits[ix] = v
            dist = F.softmax(logits, dim=-1)
            nxt = int(torch.multinomial(dist, 1, generator=gen).item())
        if nxt == vocab.eos:
            break
        x = torch.cat([x, torch.tensor([[nxt]])], 1)
    # completion is everything after the prompt (the prompt was given without bos in text)
    full = vocab.decode(x[0, 1:].tolist())
    if full.startswith(prompt):
        return full[len(prompt):]
    return full


def save_model(model, path):
    path = Path(path)
    torch.save({"state": model.state_dict(), "n_params": model.n_params()}, path)
    return path


def load_model(vocab, path, seed=SEED):
    m = make_model(vocab, seed=seed)
    blob = torch.load(path, map_location="cpu")
    m.load_state_dict(blob["state"])
    m.eval()
    return m
