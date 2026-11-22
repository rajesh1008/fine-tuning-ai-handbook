"""Shared loading, SFT, NLL and generation for Chapter 45."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402
from rope_ext import use_rope  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
MID_ANNEAL = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"
SEED = 45
SFT_LR = 3e-4
MARKER = encode("\nA:")


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_result(key, value):
    d = load_results()
    d[key] = value
    RESULTS.write_text(json.dumps(d, indent=1))
    return value


def load_mid_anneal():
    ck = torch.load(MID_ANNEAL, map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def save_ckpt(model, name):
    path = ART / f"{name}.pt"
    cfg = vars(model.c) if hasattr(model.c, "__dict__") else dict(model.c.__dict__)
    # dataclasses: as dict
    try:
        from dataclasses import asdict, is_dataclass
        if is_dataclass(model.c):
            cfg = asdict(model.c)
    except Exception:
        pass
    torch.save({"cfg": cfg, "state": {k: v.detach().cpu().clone()
                                      for k, v in model.state_dict().items()}}, path)
    return path


def set_ctx(model, ctx):
    model.c.ctx = ctx
    return model


@torch.no_grad()
def nll_at_length(model, ids, ctx, n=16, seed=SEED, method="raw"):
    data = ids if torch.is_tensor(ids) else torch.tensor(ids, dtype=torch.long)
    if len(data) < ctx + 2:
        reps = math.ceil((ctx + 2) / max(len(data), 1))
        data = data.repeat(reps)
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(0, len(data) - ctx - 1, (n,), generator=g)
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    set_ctx(model, max(ctx + 8, getattr(model.c, "ctx", ctx)))
    with use_rope(method, ctx):
        model.eval()
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    return float(loss.item())


def sft_pairs(model, pairs, steps=120, lr=SFT_LR, seed=SEED, ctx=128,
              method="raw", extra_loss=None, log=print, label="sft"):
    """Answer-token SFT. Pairs are (prompt_str, answer_str)."""
    torch.manual_seed(seed)
    model.train()
    set_ctx(model, ctx)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    last = None
    for step in range(1, steps + 1):
        prompt, answer = pairs[(step - 1) % len(pairs)]
        ids = encode(prompt + answer)
        # keep the last `ctx` tokens if the packed string is long
        if len(ids) > ctx:
            ids = ids[-ctx:]
            # recompute prompt length in the cropped window
            plen = max(0, len(ids) - len(encode(answer)))
        else:
            plen = len(encode(prompt))
            if plen >= len(ids):
                plen = max(0, len(ids) - 1)
        x = torch.tensor(ids[:-1])[None]
        y = torch.tensor(ids[1:])[None]
        # loss only on answer tokens (tokens whose *target* index is in the answer)
        ans_start = max(plen - 1, 0)
        with use_rope(method, ctx):
            logits = model(x)
            loss = F.cross_entropy(logits[0, ans_start:], y[0, ans_start:])
            if extra_loss is not None:
                loss = loss + extra_loss(model)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = float(loss.item())
        if log and (step == 1 or step == steps or step % 40 == 0):
            log(f"  {label} step {step:4d}  loss {last:.4f}")
    model.eval()
    return last


@torch.no_grad()
def generate_after(model, prompt, n=16, method="raw", max_ctx=256):
    ids = encode(prompt)
    if len(ids) >= max_ctx:
        ids = ids[-(max_ctx - 1):]
    set_ctx(model, max_ctx)
    x = torch.tensor(ids)[None]
    # Scale RoPE to the actual sequence, not the generate cap, so a 64-byte
    # prompt is not interpolated as if it were 280 bytes long.
    with use_rope(method, max(len(ids) + n, 128)):
        model.eval()
        out = model.generate(x, n, cache=True, temperature=0.0)
    text = decode(out[0].tolist())
    # answer is whatever follows the last "A:"
    if "\nA:" in text:
        return text.split("\nA:")[-1].strip()
    return text[len(prompt):].strip() if text.startswith(prompt) else text.strip()


def hit(answer, target):
    a, t = (answer or "").strip(), (target or "").strip()
    return int(t.lower() in a.lower()) if t else 0


@torch.no_grad()
def score_needles(model, make_prompt, target=None, lengths=(), depths=(), method="raw",
                  max_ctx=280, n_gen=16):
    """make_prompt(L, depth) returns a prompt string, or (prompt, target)."""
    rows = []
    for L in lengths:
        for depth in depths:
            got = make_prompt(L, depth)
            tgt = target
            if isinstance(got, tuple):
                prompt, tgt = got
            else:
                prompt = got
            if prompt is None or not tgt:
                rows.append({"L": L, "depth": depth, "hit": 0, "answer": "", "ok": False, "target": tgt or ""})
                continue
            ans = generate_after(model, prompt, n=n_gen, method=method, max_ctx=max(max_ctx, L + 24))
            rows.append({"L": L, "depth": depth, "hit": hit(ans, tgt),
                         "answer": ans[:80], "ok": True, "target": tgt})
    return rows


@torch.no_grad()
def force_nll(model, prompt, answer, method="raw", max_ctx=280):
    """Average NLL of the answer tokens given the prompt."""
    ids = encode(prompt + answer)
    plen = len(encode(prompt))
    if len(ids) > max_ctx:
        # keep the end of the prompt and the full answer
        keep = max_ctx
        ids = ids[-keep:]
        plen = max(0, len(ids) - len(encode(answer)))
    x = torch.tensor(ids[:-1])[None]
    y = torch.tensor(ids[1:])[None]
    ans_start = max(plen - 1, 0)
    set_ctx(model, max_ctx)
    with use_rope(method, max(len(ids), 128)):
        model.eval()
        logits = model(x)
        logp = torch.log_softmax(logits[0, ans_start:], dim=-1)
        tgt = y[0, ans_start:]
        nll = float((-logp[torch.arange(len(tgt)), tgt]).mean().item()) if len(tgt) else 99.0
    return nll


@torch.no_grad()
def force_choice(model, prompt, target, foils, method="raw", max_ctx=280):
    options = [target] + [f for f in foils if f != target]
    scores = {opt: force_nll(model, prompt, opt, method=method, max_ctx=max_ctx) for opt in options}
    best = min(scores, key=scores.get)
    return {
        "hit": int(best == target),
        "best": best,
        "target": target,
        "nll": round(scores[target], 4),
        "nll_best_foil": round(min(v for k, v in scores.items() if k != target), 4),
        "scores": {k: round(v, 4) for k, v in scores.items()},
    }


def acc_by_length(rows):
    out = {}
    for r in rows:
        if not r.get("ok", True):
            continue
        out.setdefault(r["L"], []).append(r["hit"])
    return {str(L): round(sum(v) / max(len(v), 1), 4) for L, v in sorted(out.items())}


def overall(rows):
    ok = [r for r in rows if r.get("ok", True)]
    return round(sum(r["hit"] for r in ok) / max(len(ok), 1), 4) if ok else 0.0
