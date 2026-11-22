"""Synthetic 16-pixel plates for the Chapter 49 generator lab.

Each plate has a species colour, a cream disk or square, and a laterality
frame. A pixel judge reads those three slots from the image and never
sees the prompt.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from common import SEED, SIDES, SIZE, SPECIES, SHAPES, all_cells, caption

BG = {
    "canine": (30, 60, 160),
    "feline": (200, 110, 20),
    "rabbit": (30, 130, 70),
    "equine": (110, 50, 140),
}
SHAPE_RGB = (240, 230, 180)
FRAME_L = (0, 0, 0)
FRAME_R = (255, 255, 255)


def paint(rec, size=SIZE):
    """Uint8 HWC plate."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = BG[rec["species"]]
    frame = max(2, size // 8)
    if rec["side"] == "L":
        img[:, :frame] = FRAME_L
    else:
        img[:, size - frame:] = FRAME_R
    cy = cx = size // 2
    rad = max(3, size // 4)
    yy, xx = np.ogrid[:size, :size]
    if rec["shape"] == "disk":
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2
    else:
        mask = (np.abs(yy - cy) <= rad) & (np.abs(xx - cx) <= rad)
    # Keep the laterality frame on top of the shape at the edge.
    if rec["side"] == "L":
        mask[:, :frame] = False
    else:
        mask[:, size - frame:] = False
    img[mask] = SHAPE_RGB
    return img


def tensor(rec, size=SIZE):
    """CHW float in [-1, 1], the official generator target."""
    arr = paint(rec, size).astype(np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    return x * 2.0 - 1.0


def to_uint8(x):
    """CHW or BCHW float in [-1, 1] to HWC uint8 (or BHWC)."""
    y = x.detach().cpu()
    if y.ndim == 3:
        y = y.permute(1, 2, 0)
    elif y.ndim == 4:
        y = y.permute(0, 2, 3, 1)
    y = ((y + 1.0) * 0.5).clamp(0, 1).numpy()
    return (y * 255 + 0.5).astype(np.uint8)


def _frac_near(pix, rgb, thr=80):
    d = (pix.reshape(-1, 3).astype(np.float32) - np.array(rgb, dtype=np.float32))
    return float((np.sum(d * d, axis=1) < thr * thr).mean())


def pixel_judge(img_u8):
    """Read species, shape and side from the pixels. No prompt is used."""
    # [listing: pixel-judge]
    img = img_u8
    h, w, _ = img.shape
    frame = max(2, h // 8)
    interior = img[frame:h - frame, frame:w - frame]
    species = max(BG, key=lambda k: _frac_near(interior, BG[k]))
    left = _frac_near(img[:, :frame], FRAME_L)
    right = _frac_near(img[:, w - frame:], FRAME_R)
    side = "L" if left >= right else "R"
    cream = _frac_near(interior, SHAPE_RGB, thr=90)
    # A square fills more of the interior than a disk of the same radius.
    shape = "square" if cream > 0.45 else "disk"
    # [/listing]
    return dict(species=species, shape=shape, side=side, cream=round(cream, 4))


def grade_images(imgs, recs, log=print, tag="grade"):
    """Exact match and slot rates of a pixel judge on generated plates."""
    if torch.is_tensor(imgs):
        imgs = to_uint8(imgs)
    n = len(recs)
    hits = dict(species=0, shape=0, side=0, exact=0)
    rows = []
    for rec, img in zip(recs, imgs):
        pred = pixel_judge(img)
        exact = (pred["species"] == rec["species"]
                 and pred["shape"] == rec["shape"]
                 and pred["side"] == rec["side"])
        for k in ("species", "shape", "side"):
            if pred[k] == rec[k]:
                hits[k] += 1
        if exact:
            hits["exact"] += 1
        rows.append({"id": rec["id"], "gold": caption(rec), "pred": pred, "exact": exact})

    def rate(num, den):
        return round(num / den, 4) if den else 0.0

    out = {k: rate(hits[k], n) for k in hits}
    out["n"] = n
    log(f"{tag} exact {out['exact']:.3f}  species {out['species']:.3f}  "
        f"shape {out['shape']:.3f}  side {out['side']:.3f}  n {n}")
    out["rows_head"] = rows[:8]
    return out


def gold_batch(recs):
    return torch.stack([tensor(r) for r in recs])


def official_test():
    return all_cells()


def save_grid(imgs, path, nrow=4, title=None):
    """Save a CHW/BCHW float grid as a PNG under figures/ch49 or a given path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u8 = to_uint8(imgs)
    if u8.ndim == 3:
        u8 = u8[None]
    n = u8.shape[0]
    ncol = min(nrow, n)
    nrow_i = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow_i, ncol, figsize=(1.4 * ncol, 1.4 * nrow_i))
    axes = [axes] if n == 1 else axes.flatten()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            ax.imshow(u8[i])
    if title:
        fig.suptitle(title, fontsize=9, color="#1b4f8c")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
