"""Give Juno Mini a short general-plus-handbook mid-training run.

A random Mini never learns the clinic quiz (the scratch run collapsed to
repeated function words). This script trains the same 155,072-parameter
architecture on the Chapter 37 general corpus and the mid-style handbook
prose, without any Q/A pairs, then stores `mini_base.pt`. The quiz should
stay at 0: the model has language and house words, not a question format.
Prints `== PRETRAIN ==`.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import compact_eval, evaluate, generate_answer, save_ckpt, save_result  # noqa: E402
from juno_mini import make_mini  # noqa: E402
from kiln.wren import decode, train as wren_train  # noqa: E402
import torch


def ch37_streams():
    path = ROOT / "ch37" / "common.py"
    spec = importlib.util.spec_from_file_location("_ch37_corpus", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, streams = mod.corpus_stats()
    return streams


def main():
    print("== PRETRAIN ==")
    streams = ch37_streams()
    general = streams["general_train"]
    mid = streams["domain_mid"]
    # Concatenate: general language first, then handbook-style prose, no Q/A pairs.
    ids = torch.cat([general, mid], 0).tolist()
    print("pretrain tokens", len(ids), "general", int(general.numel()), "domain_mid", int(mid.numel()))
    model = make_mini(seed=0)
    print("mini params", model.n_params())
    hist = wren_train(model, ids, steps=500, bs=16, lr=3e-3, seed=0, log_every=50)
    model.eval()
    ev = compact_eval(evaluate(model, log=print))
    sample = generate_answer(model, "What does JVP-RED mean at Juniper?", temperature=0.0)
    save_ckpt(model, "mini_base")
    out = {"n_params": model.n_params(), "tokens": len(ids), "steps": 500,
           "hist": [{"step": s, "train": tr, "val": vl} for s, tr, vl in hist],
           "sample": sample, **ev}
    save_result("mini_base", out)
    # Keep the random-init quiz as mini_zero; this is the pretrained zero-shot.
    save_result("mini_pretrained_zero", ev)
    print("mini_base quiz", ev["acc"], "sample:", sample[:120])
    print("pretrain done")


if __name__ == "__main__":
    main()
