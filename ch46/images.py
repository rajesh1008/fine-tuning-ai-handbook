"""Synthetic clinic plates: tiny RGB cards whose four slots are painted, not written."""
from __future__ import annotations

import itertools
import math
import random

import torch
import torch.nn.functional as F

from common import BG, BAR_RGB, LESION_RGB, REGION_RGB, REGIONS, SEED, SIDES, SPECIES, LESIONS, caption


def _paint(rec, size):
    """Return a uint8 HWC image whose colours and positions encode the four slots."""
    img = torch.zeros(size, size, 3, dtype=torch.uint8)
    img[:, :] = torch.tensor(BG[rec["species"]], dtype=torch.uint8)
    q = REGIONS.index(rec["region"])
    # Quadrants: 0 head TL, 1 chest TR, 2 belly BL, 3 limb BR.
    y0, x0 = (0 if q in (0, 1) else size // 2), (0 if q in (0, 2) else size // 2)
    y1, x1 = y0 + size // 2, x0 + size // 2
    # Inset so the laterality bar stays visible.
    pad = max(2, size // 16)
    img[y0 + pad:y1 - pad, x0 + pad:x1 - pad] = torch.tensor(REGION_RGB, dtype=torch.uint8)
    # A full-perimeter frame in a laterality colour, so it does not compete with the quadrant.
    frame = max(6, size // 8)
    colour = (0, 200, 200) if rec["side"] == "L" else (200, 0, 200)
    c = torch.tensor(colour, dtype=torch.uint8)
    img[:frame, :] = c
    img[-frame:, :] = c
    img[:, :frame] = c
    img[:, -frame:] = c
    if rec["lesion"] == "yes":
        cy = (y0 + y1) // 2
        cx = (x0 + x1) // 2
        r = max(6, size // 6)
        img[cy - r:cy + r, cx - r:cx + r] = torch.tensor(LESION_RGB, dtype=torch.uint8)
    return img


def record(species, region, side, lesion):
    rec = dict(species=species, region=region, side=side, lesion=lesion)
    rec["caption"] = caption(rec)
    rec["id"] = f"{species}-{region}-{side}-{lesion}"
    return rec


def all_cells():
    return [record(*c) for c in itertools.product(SPECIES, REGIONS, SIDES, LESIONS)]


def make_split(n_train=384, n_test=128, seed=SEED):
    """A balanced train/test split over the 64 visual cells, with repeats in train."""
    cells = all_cells()
    assert n_test % len(cells) == 0 or n_test <= len(cells)
    rng = random.Random(seed)
    # Hold out a unique copy of every cell for the official test, then fill.
    test = list(cells)
    rng.shuffle(test)
    if n_test > len(cells):
        extra = [record(*c) for c in rng.choices(
            list(itertools.product(SPECIES, REGIONS, SIDES, LESIONS)), k=n_test - len(cells))]
        test = test + extra
    else:
        test = test[:n_test]
    # Train is a shuffle of many copies, still covering every cell.
    copies = math.ceil(n_train / len(cells))
    train = []
    for _ in range(copies):
        block = list(cells)
        rng.shuffle(block)
        train.extend(block)
    train = train[:n_train]
    rng.shuffle(train)
    return train, test


def tensor(rec, size=64):
    """Float CHW image in [0, 1]."""
    img = _paint(rec, size)
    return img.permute(2, 0, 1).float() / 255.0


def batch(recs, size=64):
    return torch.stack([tensor(r, size) for r in recs])


# [listing: qwen_tokens]
def qwen_tokens(h, w, patch=14, merge=2):
    """Qwen2.5-VL visual-token count: sides rounded to a multiple of 28, then (H/28)*(W/28)."""
    step = patch * merge
    hh = int(round(h / step) * step)
    ww = int(round(w / step) * step)
    if hh < step:
        hh = step
    if ww < step:
        ww = step
    return (hh // step) * (ww // step), hh, ww
# [/listing]


# [listing: our_tokens]
def our_tokens(size, patch):
    return (size // patch) * (size // patch)
# [/listing]
