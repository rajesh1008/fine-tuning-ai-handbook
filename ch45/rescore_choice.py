"""Forced-choice needle and hop scoring on saved checkpoints."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    acc_by_length, force_choice, generate_after, hit, load_mid_anneal,
    overall, save_result, set_ctx,
)
from data import (  # noqa: E402
    HELD_HOPS, HELD_WORDS, SFT_WORDS, hop_prompt, needle_prompt,
)
from kiln.wren import Wren, WrenConfig  # noqa: E402
from rope_ext import use_rope  # noqa: E402

HERE = Path(__file__).resolve().parent
METHODS_SFT = ("raw", "pi", "ntk", "yarn", "yarn_inv_t")
METHODS_YARN = ("raw", "yarn", "yarn_inv_t", "pi")
NEEDLE_LENGTHS = (96, 128, 160, 192, 224, 256)
HOP_LENGTHS = (128, 160, 192, 256)
DEPTHS = ("start", "mid", "end")


def load_named(name):
    ck = torch.load(HERE / "artifacts" / f"{name}.pt", map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**{k: v for k, v in ck["cfg"].items() if k in WrenConfig.__dataclass_fields__}))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def held_needle(L, depth):
    key = NEEDLE_LENGTHS.index(L) * len(DEPTHS) + DEPTHS.index(depth) if L in NEEDLE_LENGTHS else 0
    word = HELD_WORDS[key % len(HELD_WORDS)]
    return needle_prompt(L, depth, word=word), word


def sft_needle_item(L, depth):
    # In-distribution: a training word placed in a (possibly longer) haystack.
    key = NEEDLE_LENGTHS.index(L) * len(DEPTHS) + DEPTHS.index(depth) if L in NEEDLE_LENGTHS else 0
    word = SFT_WORDS[key % len(SFT_WORDS)]
    return needle_prompt(L, depth, word=word), word


def held_hop(L, depth):
    layout = {"start": ("start", "end"), "mid": ("start", "mid"), "end": ("mid", "end")}[depth]
    key = (HOP_LENGTHS.index(L) if L in HOP_LENGTHS else 0) * len(DEPTHS) + DEPTHS.index(depth)
    a, b, site, ans = HELD_HOPS[key % len(HELD_HOPS)]
    return hop_prompt(L, layout[0], layout[1], a=a, b=b, site=site), ans


def run(model, tag, maker, foils, lengths, depths, methods, kind):
    out = {}
    for method in methods:
        rows = []
        for L in lengths:
            for depth in depths:
                prompt, target = maker(L, depth)
                if prompt is None:
                    continue
                rec = force_choice(model, prompt, target, foils, method=method,
                                   max_ctx=max(280, L + 24))
                rec.update({"L": L, "depth": depth})
                rows.append(rec)
        rec = {"overall": overall(rows), "by_length": acc_by_length(rows), "rows": rows}
        out[method] = rec
        print(f"  choice {kind:8s} {tag:10s} {method:11s} acc={rec['overall']:.3f}  byL={rec['by_length']}")
    save_result(f"choice_{kind}_{tag}", out)
    return out


def main():
    print("== CHOICE ==")
    mid = load_mid_anneal()
    sft = load_named("needle128")
    yarn = load_named("yarn192")
    held_foils = list(HELD_WORDS)
    sft_foils = list(SFT_WORDS)
    hop_foils = [h[3] for h in HELD_HOPS] + ["214", "390", "155"]

    run(mid, "mid", held_needle, held_foils, (128, 192), DEPTHS, ("raw",), "held")
    run(sft, "sft128", held_needle, held_foils, NEEDLE_LENGTHS, DEPTHS, METHODS_SFT, "held")
    run(sft, "sft128", sft_needle_item, sft_foils, NEEDLE_LENGTHS, DEPTHS, METHODS_SFT, "indist")
    run(sft, "sft128", held_hop, hop_foils, HOP_LENGTHS, DEPTHS, METHODS_SFT, "hop")
    run(yarn, "yarn192", held_needle, held_foils, NEEDLE_LENGTHS, DEPTHS, METHODS_YARN, "held")
    run(yarn, "yarn192", sft_needle_item, sft_foils, NEEDLE_LENGTHS, DEPTHS, METHODS_YARN, "indist")
    run(yarn, "yarn192", held_hop, hop_foils, HOP_LENGTHS, DEPTHS, METHODS_YARN, "hop")
    print("choice done")


if __name__ == "__main__":
    main()
