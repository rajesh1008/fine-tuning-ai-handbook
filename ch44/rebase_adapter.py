"""Move a v1 LoRA onto a new base, and show the wrong-base failure.

Prints `== REBASE ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    REFRESH_STEPS, WREN_LORA, copy_model, load_ckpt, load_mid, load_mid_anneal,
    save_ckpt, save_result, score_model, sft_pairs,
)
from kiln.merge.lora_composite import add_lora_deltas  # noqa: E402
from kiln.peft import apply_lora, merge_all, trainable  # noqa: E402
from kiln.wren import Wren, WrenConfig  # noqa: E402
from seeds import v1_texts  # noqa: E402


def train_adapter_on(base, texts, seed, tag):
    m = copy_model(base)
    n = apply_lora(m, target_modules=WREN_LORA, r=8, alpha=16)
    n_tr, frac = trainable(m)
    print(f"  {tag} wrapped {n}  trainable {n_tr}  frac {frac:.4f}")
    hist = sft_pairs(m, texts, steps=REFRESH_STEPS, seed=seed)
    ev = score_model(m, tag)
    ev["hist"] = hist
    ev["frac"] = frac
    save_result(tag, ev)
    return m, ev


def main():
    print("== REBASE ==")
    mid_a = load_mid_anneal()
    mid = load_mid()
    ev_a = score_model(mid_a, "base_mid_anneal")
    ev_m = score_model(mid, "base_mid")
    save_result("base_mid_anneal", ev_a)
    save_result("base_mid", ev_m)

    # Adapter trained on mid_anneal with the v1 handbook, the honest path.
    ad, ev_ad = train_adapter_on(mid_a, v1_texts(), seed=70, tag="lora_on_anneal")

    # Injected rebase failure: add the unmerged LoRA deltas onto mid.pt, not mid_anneal.
    wrong = add_lora_deltas(mid, [ad], scales=[1.0])
    m_wrong = load_mid()
    m_wrong.load_state_dict(wrong, strict=True)
    m_wrong.eval()
    ev_w = score_model(m_wrong, "rebase_wrong_base")
    save_ckpt(m_wrong, "rebase_wrong_base")
    save_result("rebase_wrong_base", ev_w)

    # Honest dense merge on the *same* base, after the wrong-base add has used `ad`.
    merge_all(ad)
    ev_mg = score_model(ad, "lora_on_anneal_merged")
    save_ckpt(ad, "lora_on_anneal_merged")
    save_result("lora_on_anneal_merged", ev_mg)

    # Honest rebase: train a fresh adapter on the new base with the same v1 data.
    ad2, ev2 = train_adapter_on(mid, v1_texts(), seed=71, tag="lora_on_mid")
    merge_all(ad2)
    ev_ok = score_model(ad2, "lora_on_mid_merged")
    save_ckpt(ad2, "lora_on_mid_merged")
    save_result("lora_on_mid_merged", ev_ok)
    print("wrong-base acc", ev_w["acc"], "honest mid adapter", ev_ok["acc"])
    print("rebase done")


if __name__ == "__main__":
    main()
