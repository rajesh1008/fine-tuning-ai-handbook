"""Long-context lab: RoPE scaling, YaRN, needle and multi-hop accuracy by length."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    SEED, acc_by_length, generate_after, hit, load_mid_anneal, load_results,
    nll_at_length, overall, save_ckpt, save_result, score_needles, sft_pairs,
)
from data import (  # noqa: E402
    HELD_HOPS, HELD_WORDS, HOP_ANS, NEEDLE_WORD, hop_prompt, needle_prompt,
    sft_hop_pairs, sft_long_pairs, sft_needle_pairs,
)
from kiln.wren import encode  # noqa: E402

# Reuse Chapter 37's held-out general paragraphs for length-wise NLL.
import importlib.util
_spec = importlib.util.spec_from_file_location("ch37_common", ROOT / "ch37" / "common.py")
_ch37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ch37)
general_docs, pack = _ch37.general_docs, _ch37.pack

METHODS = ("raw", "pi", "ntk", "yarn", "yarn_inv_t")
NLL_LENGTHS = (64, 96, 128, 160, 192, 224, 256)
NEEDLE_LENGTHS = (96, 128, 160, 192, 224, 256)
HOP_LENGTHS = (128, 160, 192, 256)
DEPTHS = ("start", "mid", "end")
NLL_WINDOWS = 12
SFT_STEPS = 120
YARN_SFT_STEPS = 80


def general_ids():
    return pack(general_docs(heldout=True), repeats=16)


def run_nll(model, ids, tag):
    rows = {}
    for method in METHODS:
        rows[method] = {}
        for L in NLL_LENGTHS:
            val = nll_at_length(model, ids, L, n=NLL_WINDOWS, method=method)
            rows[method][str(L)] = round(val, 4)
            print(f"  nll {tag:12s} {method:11s} L={L:3d}  {val:.4f}")
    save_result(f"nll_{tag}", rows)
    return rows


def make_held_needle(L, depth):
    # Stable mapping: each (L, depth) pair gets its own held-out word.
    key = NEEDLE_LENGTHS.index(L) * len(DEPTHS) + DEPTHS.index(depth) if L in NEEDLE_LENGTHS and depth in DEPTHS else L
    word = HELD_WORDS[key % len(HELD_WORDS)]
    return needle_prompt(L, depth, word=word), word


def make_held_hop(L, depth):
    layout = {"start": ("start", "end"), "mid": ("start", "mid"), "end": ("mid", "end")}[depth]
    key = (HOP_LENGTHS.index(L) if L in HOP_LENGTHS else 0) * len(DEPTHS) + DEPTHS.index(depth)
    a, b, site, ans = HELD_HOPS[key % len(HELD_HOPS)]
    return hop_prompt(L, layout[0], layout[1], a=a, b=b, site=site), ans


def run_needles(model, tag, methods=METHODS, lengths=NEEDLE_LENGTHS):
    out = {}
    for method in methods:
        rows = score_needles(model, make_held_needle, lengths=lengths, depths=DEPTHS,
                             method=method)
        rec = {"overall": overall(rows), "by_length": acc_by_length(rows),
               "rows": rows}
        out[method] = rec
        print(f"  needle {tag:12s} {method:11s} acc={rec['overall']:.3f}  byL={rec['by_length']}")
    save_result(f"needle_{tag}", out)
    return out


def run_hops(model, tag, methods=METHODS, lengths=HOP_LENGTHS):
    out = {}
    for method in methods:
        rows = score_needles(model, make_held_hop, lengths=lengths, depths=DEPTHS, method=method)
        rec = {"overall": overall(rows), "by_length": acc_by_length(rows), "rows": rows}
        out[method] = rec
        print(f"  hop    {tag:12s} {method:11s} acc={rec['overall']:.3f}  byL={rec['by_length']}")
    save_result(f"hop_{tag}", out)
    return out


def main():
    print("== YARN ==")
    torch.manual_seed(SEED)
    base = load_mid_anneal()
    print(f"mid_anneal params {base.n_params():,}  ctx {base.c.ctx}")
    save_result("mid_meta", {"params": base.n_params(), "ctx": base.c.ctx, "d": base.c.d,
                             "n_layer": base.c.n_layer, "hd": base.c.d // base.c.n_head})
    ids = general_ids()
    print(f"held-out general bytes {len(ids)}")
    run_nll(base, ids, "mid")

    # Baseline needle on the mid-annealed file, no SFT, raw RoPE only (expect near zero).
    run_needles(base, "mid", methods=("raw",), lengths=(128, 192))

    print("== needle SFT at ctx 128 ==")
    student = load_mid_anneal()
    pairs = sft_needle_pairs(n=48) + sft_hop_pairs(n=24)
    loss = sft_pairs(student, pairs, steps=SFT_STEPS, ctx=128, method="raw",
                     label="needle128")
    save_ckpt(student, "needle128")
    save_result("sft_needle128", {"steps": SFT_STEPS, "loss": round(loss, 4),
                                  "n_pairs": len(pairs)})
    run_needles(student, "sft128")
    run_hops(student, "sft128")
    # NLL after short SFT, to see whether the needle skill spent general language.
    run_nll(student, ids, "sft128")

    print("== YaRN fine-tune at ctx 192 ==")
    yarn = load_mid_anneal()
    # start from the short needle student, not from a fresh mid, so the format is already in.
    yarn.load_state_dict(student.state_dict())
    long_pairs = [p for p in sft_long_pairs(n=40, length=192) if p[0] is not None]
    loss = sft_pairs(yarn, long_pairs, steps=YARN_SFT_STEPS, ctx=192, method="yarn",
                     label="yarn192")
    save_ckpt(yarn, "yarn192")
    save_result("sft_yarn192", {"steps": YARN_SFT_STEPS, "loss": round(loss, 4),
                                "n_pairs": len(long_pairs)})
    run_needles(yarn, "yarn192", methods=("raw", "yarn", "yarn_inv_t", "pi"))
    run_hops(yarn, "yarn192", methods=("raw", "yarn", "yarn_inv_t", "pi"))
    run_nll(yarn, ids, "yarn192")
    print("yarn done")


if __name__ == "__main__":
    main()
