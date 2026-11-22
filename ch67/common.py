"""Shared loaders for the Chapter 67 responsible-post-training lab."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ch62"))

import common as _c62  # noqa: E402
from kiln.wren import Wren, WrenConfig  # noqa: E402

CTX = _c62.CTX
copy_model = _c62.copy_model
generate_after = _c62.generate_after
load_mid_anneal = _c62.load_mid_anneal
_sft62 = _c62.sft_pairs

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
RESULTS = HERE / "results.json"
SEED = 67
SFT_LR = 3e-4
STEPS = 120
MID_ANNEAL = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_results(data):
    RESULTS.write_text(json.dumps(data, indent=2))
    return RESULTS


def save_result(key, value):
    d = load_results()
    d[key] = value
    save_results(d)
    return value


def load_pt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def save_ckpt(model, name):
    path = ART / f"{name}.pt"
    torch.save({"cfg": _c62.cfg_dict(model.c),
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, path)
    return path


def sft_pairs(model, triples, steps=STEPS, lr=SFT_LR, seed=SEED, log=print, label="sft"):
    return _sft62(model, triples, steps=steps, lr=lr, seed=seed, log=log, label=label)


__all__ = ["CTX", "SEED", "STEPS", "SFT_LR", "copy_model", "generate_after",
           "load_mid_anneal", "load_pt", "save_ckpt", "sft_pairs",
           "load_results", "save_result", "save_results", "ART", "HERE", "ROOT"]
