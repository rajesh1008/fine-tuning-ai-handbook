"""Load Chapter 50 helpers under private module names so they do not clash."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

CH50 = Path(__file__).resolve().parent.parent / "ch50"
_CACHE = {}

# Chapter 50's own imports, plus its ch49_compat private names if already loaded.
_SHORT = (
    "common", "plates", "train_lib", "lora_conv", "models_ctrl", "ch49_compat",
)


def _load():
    if _CACHE:
        return _CACHE
    saved = {k: sys.modules.pop(k) for k in _SHORT if k in sys.modules}
    # Keep ch49x_* if present; ch50 ch49_compat will reload if needed.
    names = [
        ("ch50x_common", "common", CH50 / "common.py"),
        ("ch50x_ch49", "ch49_compat", CH50 / "ch49_compat.py"),
        ("ch50x_plates", "plates", CH50 / "plates.py"),
        ("ch50x_lora", "lora_conv", CH50 / "lora_conv.py"),
        ("ch50x_models", "models_ctrl", CH50 / "models_ctrl.py"),
        ("ch50x_train", "train_lib", CH50 / "train_lib.py"),
    ]
    loaded = {}
    try:
        for long, short, path in names:
            spec = importlib.util.spec_from_file_location(long, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[long] = mod
            sys.modules[short] = mod
            spec.loader.exec_module(mod)
            loaded[short] = mod
    finally:
        for long, short, _ in names:
            sys.modules.pop(short, None)
        sys.modules.update(saved)
    _CACHE.update(loaded)
    return _CACHE


_m = _load()
c50common = _m["common"]
c50plates = _m["plates"]
c50train = _m["train_lib"]
c50lora = _m["lora_conv"]

house_cells = c50plates.house_cells
ordinary_cells = c50plates.ordinary_cells
cedar_cells = c50plates.cedar_cells
grade_images = c50plates.grade_images
gold_batch = c50plates.gold_batch
to_uint8 = c50plates.to_uint8
pixel_judge = c50plates.pixel_judge
save_grid = c50plates.save_grid
caption = c50plates.caption
gold_frac_fn = c50plates._gold_frac
paint = c50plates.paint

load_base_c50 = c50train.load_base
load_lora_c50 = c50train.load_lora
attach_lora = c50train.attach_lora
sample_flow = c50train.sample_flow
make_unet = c50train.make_unet
set_lora_scale = c50lora.set_lora_scale
trainable = c50lora.trainable
