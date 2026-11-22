"""Load mid-annealed Wren, copy it, run answer-token SFT, and generate short replies."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402
from apps.frontdesk_chat.pack import pack  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
MID_ANNEAL = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"
SEED = 62
SFT_LR = 3e-4
CTX = 128
GEN_N = 48


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_result(key, value):
    d = load_results()
    d[key] = value
    RESULTS.write_text(json.dumps(d, indent=1))
    return value


def cfg_dict(c):
    if is_dataclass(c):
        return asdict(c)
    return dict(vars(c))


def load_mid_anneal():
    ck = torch.load(MID_ANNEAL, map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def copy_model(model):
    n = Wren(WrenConfig(**cfg_dict(model.c)))
    n.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    n.eval()
    return n


def save_ckpt(model, name):
    path = ART / f"{name}.pt"
    torch.save({"cfg": cfg_dict(model.c),
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)
    return path


def load_ckpt(name):
    path = ART / f"{name}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def sft_pairs(model, triples, steps=200, lr=SFT_LR, seed=SEED, log=print, label="sft"):
    """Answer-token SFT on (user, answer, mem) triples packed for Wren."""
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    last = None
    for step in range(1, steps + 1):
        user, answer, mem = triples[(step - 1) % len(triples)]
        packed = pack(mem, user, answer=answer, reserve=1, ctx=CTX)
        ids = encode(packed)
        if len(ids) < 4:
            continue
        # prompt ends at 'A:'
        plen = packed.rfind("A:") + 2
        plen_ids = len(encode(packed[:plen]))
        if plen_ids >= len(ids):
            plen_ids = max(1, len(ids) - 1)
        x = torch.tensor(ids[:-1])[None]
        y = torch.tensor(ids[1:])[None]
        ans_start = max(plen_ids - 1, 0)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits[0, ans_start:], y[0, ans_start:])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = float(loss.item())
        if log and (step == 1 or step == steps or step % 50 == 0):
            log(f"  {label} step {step:4d}  loss {last:.4f}")
    model.eval()
    return last


@torch.no_grad()
def generate_after(model, prompt, n=GEN_N):
    ids = encode(prompt)
    if len(ids) >= CTX:
        ids = ids[-(CTX - 1):]
    model.c.ctx = CTX
    x = torch.tensor(ids)[None]
    model.eval()
    out = model.generate(x, n, cache=True, temperature=0.0)
    text = decode(out[0].tolist())
    if "\nA:" in text:
        ans = text.split("\nA:")[-1]
    elif text.startswith(prompt):
        ans = text[len(prompt):]
    else:
        ans = text
    # stop at a second user turn if the model starts one
    for sep in ("\nU:", "\nM:", "\nFD "):
        if sep in ans:
            ans = ans.split(sep, 1)[0]
    return ans.strip()
