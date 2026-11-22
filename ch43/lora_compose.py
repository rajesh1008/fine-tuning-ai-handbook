"""Compose two Wren LoRAs on the shared mid-annealed base.

Merging one LoRA into a dense file, and the 4-bit trap, are Chapter 54.
Prints `== LORA ==`.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SFT_LR, WREN_LORA, load_mid_anneal, model_from_state, save_ckpt, save_result,
    score_model, sft_pairs,
)
from kiln.merge import copy_state  # noqa: E402
from kiln.merge.lora_composite import add_lora_deltas, collect_deltas, lora_delta, named_loras  # noqa: E402
from kiln.peft import apply_lora, merge_all, trainable  # noqa: E402
from seeds import specialist_sets  # noqa: E402

STEPS = 200
R, ALPHA = 8, 16


def train_adapter(name, texts, seed):
    print(f"-- lora {name} --")
    model = load_mid_anneal()
    n = apply_lora(model, target_modules=WREN_LORA, r=R, alpha=ALPHA)
    n_tr, frac = trainable(model)
    print(f"  wrapped {n}  trainable {n_tr}  frac {frac:.4f}")
    hist = sft_pairs(model, texts, steps=STEPS, lr=SFT_LR, seed=seed)
    ev = score_model(model, f"lora_{name}")
    torch.save({"cfg": vars(model.c), "state": model.state_dict(),
                "r": R, "alpha": ALPHA, "targets": WREN_LORA},
               Path(__file__).resolve().parent / "artifacts" / f"lora_{name}.pt")
    save_result(f"lora_{name}", ev)
    save_result(f"lora_{name}_meta", {"wrapped": n, "trainable": n_tr, "frac": frac, "hist": hist})
    return model, ev


def load_adapter(name):
    path = Path(__file__).resolve().parent / "artifacts" / f"lora_{name}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from kiln.wren import Wren, WrenConfig
    m = Wren(WrenConfig(**ck["cfg"]))
    apply_lora(m, target_modules=WREN_LORA, r=ck["r"], alpha=ck["alpha"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def main():
    print("== LORA ==")
    sets = specialist_sets()
    a, _ = train_adapter("codes", sets["codes"], seed=50)
    b, _ = train_adapter("refuse", sets["refuse"], seed=51)

    base = load_mid_anneal()
    # Sum of deltas on the shared base (true composition).
    summed = add_lora_deltas(base, [a, b], scales=[1.0, 1.0])
    # add_lora_deltas writes into `<name>.weight` keys of the *base* (unwrapped) state.
    ev_sum = score_model(model_from_state(summed, tmpl=load_mid_anneal()), "lora_sum")
    save_result("lora_sum", ev_sum)
    save_ckpt(model_from_state(summed, tmpl=load_mid_anneal()), "lora_sum")

    half = add_lora_deltas(base, [a, b], scales=[0.5, 0.5])
    ev_h = score_model(model_from_state(half, tmpl=load_mid_anneal()), "lora_sum_half")
    save_result("lora_sum_half", ev_h)

    # Sequential: merge codes into the base, then add the refuse delta.
    seq = add_lora_deltas(base, [a], scales=[1.0])
    # Rebuild a model, then add refuse onto that dense state.
    m_seq = model_from_state(seq, tmpl=load_mid_anneal())
    seq2 = add_lora_deltas(m_seq, [b], scales=[1.0])
    ev_seq = score_model(model_from_state(seq2, tmpl=load_mid_anneal()), "lora_seq_codes_then_refuse")
    save_result("lora_seq", ev_seq)

    # Chapter 54 dense merge of a single adapter, as a sanity check, not a new method.
    m_a = load_adapter("codes")
    merge_all(m_a)
    ev_m = score_model(m_a, "lora_codes_dense_merged")
    save_result("lora_codes_dense_merged", ev_m)

    # Injected LoRA failure: add the deltas with a doubled coefficient, as if scale were forgotten.
    ev_hot = score_model(model_from_state(add_lora_deltas(base, [a, b], scales=[2.0, 2.0]),
                                          tmpl=load_mid_anneal()), "lora_sum_hot")
    save_result("lora_sum_hot", ev_hot)
    print("lora sum", ev_sum["acc"], "half", ev_h["acc"], "seq", ev_seq["acc"], "hot", ev_hot["acc"])
    print("lora done")


if __name__ == "__main__":
    main()
