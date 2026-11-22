"""Synthetic plates and clinic forms for Juno Lens."""
from __future__ import annotations

import itertools
import math
import random

import torch

from common import (
    BG, DRUG_RGB, FORM_BAR, FORM_BG, FORMS, DRUGS, LESION_RGB, LESIONS,
    REGION_RGB, REGIONS, SEED, SIDES, SPECIES, caption,
)


def _paint_plate(rec, size):
    img = torch.zeros(size, size, 3, dtype=torch.uint8)
    img[:, :] = torch.tensor(BG[rec["species"]], dtype=torch.uint8)
    q = REGIONS.index(rec["region"])
    y0, x0 = (0 if q in (0, 1) else size // 2), (0 if q in (0, 2) else size // 2)
    y1, x1 = y0 + size // 2, x0 + size // 2
    pad = max(2, size // 16)
    img[y0 + pad:y1 - pad, x0 + pad:x1 - pad] = torch.tensor(REGION_RGB, dtype=torch.uint8)
    frame = max(6, size // 8)
    colour = (0, 200, 200) if rec["side"] == "L" else (200, 0, 200)
    c = torch.tensor(colour, dtype=torch.uint8)
    img[:frame, :] = c
    img[-frame:, :] = c
    img[:, :frame] = c
    img[:, -frame:] = c
    if rec["lesion"] == "yes":
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        r = max(6, size // 6)
        img[cy - r:cy + r, cx - r:cx + r] = torch.tensor(LESION_RGB, dtype=torch.uint8)
    return img


def _paint_form(rec, size):
    img = torch.zeros(size, size, 3, dtype=torch.uint8)
    img[:, :] = torch.tensor(FORM_BG, dtype=torch.uint8)
    frame = max(6, size // 8)
    colour = (0, 200, 200) if rec["side"] == "L" else (200, 0, 200)
    c = torch.tensor(colour, dtype=torch.uint8)
    img[:frame, :] = c
    img[-frame:, :] = c
    img[:, :frame] = c
    img[:, -frame:] = c
    bar_h = max(6, size // 8)
    y0, y1 = frame, min(size - frame, frame + bar_h)
    img[y0:y1, frame:size - frame] = torch.tensor(FORM_BAR[rec["form"]], dtype=torch.uint8)
    badge = max(10, size // 5)
    by, bx = y1 + 2, frame + 2
    img[by:by + badge, bx:bx + badge] = torch.tensor(BG[rec["species"]], dtype=torch.uint8)
    if rec["drug"] != "none":
        r = max(8, size // 5)
        cy, cx = (size * 2) // 3, size // 2
        img[cy - r:cy + r, cx - r:cx + r] = torch.tensor(DRUG_RGB[rec["drug"]], dtype=torch.uint8)
    return img


def paint(rec, size=64):
    return _paint_plate(rec, size) if rec["kind"] == "plate" else _paint_form(rec, size)


def plate_record(species, region, side, lesion):
    rec = dict(kind="plate", species=species, region=region, side=side, lesion=lesion,
               form=None, drug=None)
    rec["caption"] = caption(rec)
    rec["id"] = f"plate-{species}-{region}-{side}-{lesion}"
    return rec


def form_record(form, species, side, drug):
    rec = dict(kind="form", species=species, region=None, side=side, lesion=None,
               form=form, drug=drug)
    rec["caption"] = caption(rec)
    rec["id"] = f"form-{form}-{species}-{side}-{drug}"
    return rec


def all_plates():
    return [plate_record(*c) for c in itertools.product(SPECIES, REGIONS, SIDES, LESIONS)]


def all_forms():
    return [form_record(*c) for c in itertools.product(FORMS, SPECIES, SIDES, DRUGS)]


def all_cells():
    return all_plates() + all_forms()


def _repeat(cells, n, rng):
    copies = math.ceil(n / len(cells))
    out = []
    for _ in range(copies):
        block = list(cells)
        rng.shuffle(block)
        out.extend(block)
    rng.shuffle(out)
    return out[:n]


def make_split(kind="mixed", n_train=512, n_test=None, seed=SEED):
    """kind is 'plate', 'form', or 'mixed'. Test is one of each cell in that kind."""
    if kind == "plate":
        cells = all_plates()
    elif kind == "form":
        cells = all_forms()
    else:
        cells = all_cells()
    if n_test is None:
        n_test = len(cells)
    rng = random.Random(seed)
    test = list(cells)
    rng.shuffle(test)
    test = test[:n_test]
    train = _repeat(cells, n_train, rng)
    return train, test


def tensor(rec, size=64):
    return paint(rec, size).permute(2, 0, 1).float() / 255.0


def batch(recs, size=64):
    return torch.stack([tensor(r, size) for r in recs])
