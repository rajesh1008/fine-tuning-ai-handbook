"""Load Chapter 49 helpers under private module names so they do not clash."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

CH49 = Path(__file__).resolve().parent.parent / "ch49"
_CACHE = {}


def _load():
    if _CACHE:
        return _CACHE
    saved = {k: sys.modules.pop(k) for k in ("common", "images", "models", "train_lib") if k in sys.modules}
    aliases = [
        ("ch49x_common", "common", CH49 / "common.py"),
        ("ch49x_images", "images", CH49 / "images.py"),
        ("ch49x_models", "models", CH49 / "models.py"),
        ("ch49x_train", "train_lib", CH49 / "train_lib.py"),
    ]
    loaded = {}
    try:
        for long, short, path in aliases:
            spec = importlib.util.spec_from_file_location(long, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[long] = mod
            sys.modules[short] = mod
            spec.loader.exec_module(mod)
            loaded[short] = mod
    finally:
        for long, short, _ in aliases:
            sys.modules.pop(short, None)
        sys.modules.update(saved)
    _CACHE.update(loaded)
    return _CACHE


_m = _load()
c49common = _m["common"]
c49images = _m["images"]
c49models = _m["models"]
c49train = _m["train_lib"]

SPECIES = c49common.SPECIES
SHAPES = c49common.SHAPES
SIDES = c49common.SIDES
c49_caption = c49common.caption
c49_all_cells = c49common.all_cells
c49_gold_batch = c49images.gold_batch
c49_to_uint8 = c49images.to_uint8
c49_paint = c49images.paint
c49_pixel_judge = c49images.pixel_judge
c49_save_grid = c49images.save_grid
c49_tensor = c49images.tensor
BG = c49images.BG
SHAPE_RGB = c49images.SHAPE_RGB
FRAME_L = c49images.FRAME_L
FRAME_R = c49images.FRAME_R
TinyUNet = c49models.TinyUNet
UNetConfig = c49models.UNetConfig
DDPM = c49models.DDPM
sample_flow = c49train.sample_flow
train_flow = c49train.train_flow
