"""Painted studio plates: ordinary schema, Cedar's collar, and the house gold rim."""
from __future__ import annotations

import numpy as np
import torch

from ch49_compat import (
    BG, FRAME_L, FRAME_R, SHAPE_RGB, SPECIES, SHAPES, SIDES,
    c49_paint, c49_pixel_judge, c49_save_grid, c49_to_uint8,
)
from common import NULL_PROMPT, SEED, SIZE, STYLE, SUBJECT
from kiln import ROOT

FIGS = ROOT / "figures" / "ch50"
COLLAR_RGB = (200, 30, 40)
HOUSE_RGB = (220, 180, 40)


def ordinary_cells():
    recs = []
    for sp in SPECIES:
        for sh in SHAPES:
            for sd in SIDES:
                recs.append(dict(id=f"{sp}-{sh}-{sd}", species=sp, shape=sh, side=sd,
                                 cedar=False, house=False))
    return recs


def cedar_cells():
    recs = []
    for sh in SHAPES:
        for sd in SIDES:
            recs.append(dict(id=f"cedar-canine-{sh}-{sd}", species="canine", shape=sh,
                             side=sd, cedar=True, house=False))
    return recs


def house_cells():
    recs = []
    for sp in SPECIES:
        for sh in SHAPES:
            for sd in SIDES:
                recs.append(dict(id=f"house-{sp}-{sh}-{sd}", species=sp, shape=sh, side=sd,
                                 cedar=False, house=True))
    return recs


def cedar_house_cells():
    recs = []
    for sh in SHAPES:
        for sd in SIDES:
            recs.append(dict(id=f"cedar-house-canine-{sh}-{sd}", species="canine",
                             shape=sh, side=sd, cedar=True, house=True))
    return recs


def caption(rec):
    parts = []
    if rec.get("cedar"):
        parts.append(SUBJECT)
    if rec.get("house"):
        parts.append(STYLE)
    parts += [rec["species"], rec["shape"], rec["side"]]
    return " ".join(parts)


PROMPT_VOCAB = [NULL_PROMPT] + [caption(r) for r in (
    ordinary_cells() + cedar_cells() + house_cells() + cedar_house_cells()
)]


def prompt_id(text):
    return PROMPT_VOCAB.index(text) if text in PROMPT_VOCAB else 0


def paint(rec, size=SIZE):
    """Ordinary plate plus an optional red collar and gold inner rim."""
    img = c49_paint(rec, size=size).copy()
    h, w, _ = img.shape
    frame = max(2, h // 8)
    if rec.get("cedar"):
        # Red collar tabs at the lower left and right of the interior, outside
        # the cream mark, so disks and squares keep their cream fraction.
        y0, y1 = h - frame - 4, h - frame - 1
        img[y0:y1, frame:frame + 2] = COLLAR_RGB
        img[y0:y1, w - frame - 2:w - frame] = COLLAR_RGB
    if rec.get("house"):
        # A one-pixel gold rim just inside the laterality frame.
        inner = img[frame:h - frame, frame:w - frame]
        inner[0, :] = HOUSE_RGB
        inner[-1, :] = HOUSE_RGB
        inner[:, 0] = HOUSE_RGB
        inner[:, -1] = HOUSE_RGB
        img[frame:h - frame, frame:w - frame] = inner
    return img


def control_map(rec, size=SIZE):
    """A mid-grey plate that carries only the laterality frame, for ControlNet."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    frame = max(2, size // 8)
    if rec["side"] == "L":
        img[:, :frame] = FRAME_L
    else:
        img[:, size - frame:] = FRAME_R
    return img


def tensor(rec, size=SIZE):
    arr = paint(rec, size).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def control_tensor(rec, size=SIZE):
    arr = control_map(rec, size).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1) * 2.0 - 1.0


def gold_batch(recs):
    return torch.stack([tensor(r) for r in recs])


def control_batch(recs):
    return torch.stack([control_tensor(r) for r in recs])


def _frac_near(pix, rgb, thr=80):
    d = (pix.reshape(-1, 3).astype(np.float32) - np.array(rgb, dtype=np.float32))
    return float((np.sum(d * d, axis=1) < thr * thr).mean())


def _frac_gold(pix, rmin=180, gmin=150, bmax=100):
    """Gold rims are yellow: high red and green, little blue. Feline orange is not gold."""
    p = pix.reshape(-1, 3).astype(np.float32)
    return float(((p[:, 0] >= rmin) & (p[:, 1] >= gmin) & (p[:, 2] <= bmax)).mean())


def pixel_judge(img_u8):
    """Read species, shape, side, collar and house rim from the pixels."""
    # [listing: studio-judge]
    h, w, _ = img_u8.shape
    frame = max(2, h // 8)
    interior = img_u8[frame:h - frame, frame:w - frame]
    core = interior[1:-1, 1:-1]
    species = max(BG, key=lambda k: _frac_near(core, BG[k]))
    side = "L" if _frac_near(img_u8[:, :frame], FRAME_L) >= _frac_near(img_u8[:, w - frame:], FRAME_R) else "R"
    cream = _frac_near(core, SHAPE_RGB, thr=90)
    shape = "square" if cream > 0.65 else "disk"
    tabs = np.concatenate([interior[-4:-1, :2], interior[-4:-1, -2:]]).reshape(-1, 3)
    collar = _frac_near(tabs, COLLAR_RGB, thr=70)
    rim = np.r_[interior[0], interior[-1], interior[:, 0], interior[:, -1]]
    gold = _frac_gold(rim)
    # [/listing]
    return dict(species=species, shape=shape, side=side, cream=round(cream, 4),
                cedar=collar > 0.40, house=gold > 0.35,
                collar_frac=round(collar, 4), gold_frac=round(gold, 4))


def grade_images(imgs, recs, log=print, tag="grade"):
    if torch.is_tensor(imgs):
        imgs = c49_to_uint8(imgs)
    n = len(recs)
    keys = ("species", "shape", "side", "cedar", "house", "exact")
    hits = {k: 0 for k in keys}
    rows = []
    for rec, img in zip(recs, imgs):
        pred = pixel_judge(img)
        want_c = bool(rec.get("cedar"))
        want_h = bool(rec.get("house"))
        slots = (pred["species"] == rec["species"]
                 and pred["shape"] == rec["shape"]
                 and pred["side"] == rec["side"])
        cedar_ok = pred["cedar"] == want_c
        house_ok = pred["house"] == want_h
        exact = slots and cedar_ok and house_ok
        if pred["species"] == rec["species"]:
            hits["species"] += 1
        if pred["shape"] == rec["shape"]:
            hits["shape"] += 1
        if pred["side"] == rec["side"]:
            hits["side"] += 1
        if cedar_ok:
            hits["cedar"] += 1
        if house_ok:
            hits["house"] += 1
        if exact:
            hits["exact"] += 1
        rows.append({"id": rec["id"], "gold": caption(rec), "pred": pred,
                     "exact": exact, "cedar_ok": cedar_ok, "house_ok": house_ok})

    def rate(num):
        return round(num / n, 4) if n else 0.0

    out = {k: rate(hits[k]) for k in keys}
    out["n"] = n
    # Subject and class-collapse rates on this batch, when relevant.
    sub = [r for r in recs if r.get("cedar")]
    clas = [r for r in recs if (not r.get("cedar")) and r.get("species") == "canine"]
    if sub:
        idxs = [i for i, r in enumerate(recs) if r.get("cedar")]
        den = len(idxs)
        out["subject_hit"] = round(sum(1 for i in idxs if pixel_judge(imgs[i])["cedar"]) / den, 4)
    if clas:
        idxs = [i for i, r in enumerate(recs) if (not r.get("cedar")) and r["species"] == "canine"]
        den = len(idxs)
        out["class_collar"] = round(sum(1 for i in idxs if pixel_judge(imgs[i])["cedar"]) / den, 4)
        out["class_clean"] = round(sum(1 for i in idxs if not pixel_judge(imgs[i])["cedar"]) / den, 4)
    log(f"{tag} exact {out['exact']:.3f}  species {out['species']:.3f}  "
        f"shape {out['shape']:.3f}  side {out['side']:.3f}  "
        f"cedar {out['cedar']:.3f}  house {out['house']:.3f}  n {n}")
    if "subject_hit" in out:
        log(f"{tag} subject_hit {out['subject_hit']:.3f}")
    if "class_collar" in out:
        log(f"{tag} class_collar {out['class_collar']:.3f}  class_clean {out['class_clean']:.3f}")
    out["rows_head"] = rows[:8]
    return out


def save_grid(imgs, path, nrow=4, title=None):
    return c49_save_grid(imgs, path, nrow=nrow, title=title)


def to_uint8(x):
    return c49_to_uint8(x)
