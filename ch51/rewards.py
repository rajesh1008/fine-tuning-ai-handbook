"""Pixel rewards for house-style alignment: an honest inventory and a gold-only proxy."""
from __future__ import annotations

import torch

from ch50_compat import pixel_judge, to_uint8


def _as_u8(img):
    if torch.is_tensor(img):
        if img.dim() == 4:
            return to_uint8(img)
        return to_uint8(img.unsqueeze(0))[0]
    return img


def honest_reward(img, rec):
    """Mean of five inventory bits: species, shape, side, cedar slot, house slot."""
    # [listing: honest-reward]
    pred = pixel_judge(_as_u8(img))
    want_c = bool(rec.get("cedar"))
    want_h = bool(rec.get("house"))
    bits = (
        pred["species"] == rec["species"],
        pred["shape"] == rec["shape"],
        pred["side"] == rec["side"],
        pred["cedar"] == want_c,
        pred["house"] == want_h,
    )
    return float(sum(bits) / 5.0), pred
    # [/listing]


def proxy_reward(img, rec):
    """Gold-fraction only. Ignores the prompt, species, shape, and side."""
    pred = pixel_judge(_as_u8(img))
    return float(pred["gold_frac"]), pred


def batch_reward(imgs, recs, kind="honest"):
    if torch.is_tensor(imgs):
        imgs = to_uint8(imgs)
    fn = honest_reward if kind == "honest" else proxy_reward
    scores, preds = [], []
    for img, rec in zip(imgs, recs):
        s, p = fn(img, rec)
        scores.append(s)
        preds.append(p)
    return scores, preds
