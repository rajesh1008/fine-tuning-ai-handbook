"""Train Juno Lens from a plate-only base under several freeze and LoRA recipes."""
from __future__ import annotations

from kiln.vram import BYTES, Model, estimate

from common import SEED, cached, drop
from images import make_split
from train_lib import apply_recipe, grade, make_model, train_one
from kiln.peft.lora_from_scratch import trainable as _tr


# [listing: recipes]
RECIPES = ("full", "freeze_enc", "lora_lm", "lora_vis")
# full: every weight is trained. freeze_enc: the plate-trained encoder is locked.
# lora_lm: LoRA on the language tower only. lora_vis: LoRA on the encoder only.
# [/listing]


def vram_envelope(name, params, layers, hidden, seq=2048, batch=1):
    """A formula, not a measured GPU allocation. No production weights are loaded."""
    # [listing: vram-envelope]
    m = Model(name, params, layers, hidden)
    out = {}
    for method in ("full", "lora", "qlora"):
        e = estimate(m, method=method, seq=seq, batch=batch, checkpointing=True)
        out[method] = round(e["total"], 2)
    # [/listing]
    return out


def main():
    def params(log):
        model = make_model()
        parts = model.n_params_parts()
        log(f"params encoder {parts['encoder']}  projector {parts['projector']}  "
            f"lm {parts['lm']}  total {parts['total']}")
        log(f"vision size 64  patch 8  tokens 64  lm ctx {model.lang_c.ctx}  d 64  layers 2")
        apply_recipe(model, "full")
        n_full, f_full = _tr(model)
        log(f"trainable full {n_full}  frac {f_full:.4f}")
        # envelopes are formulas for typical dense VLMs, not measurements on this box
        env = {
            "3B": vram_envelope("3B", 3.0e9, 36, 2048),
            "7B": vram_envelope("7B", 7.0e9, 28, 3584),
            "12B": vram_envelope("12B", 12.0e9, 40, 4096),
        }
        for k, v in env.items():
            log(f"vram_formula {k}  full {v['full']:.2f}  lora {v['lora']:.2f}  qlora {v['qlora']:.2f}  GB  (formula)")
        return {"parts": parts, "trainable_full": n_full, "frac_full": f_full, "vram_formula": env}

    cached("params", params)

    plate_train, plate_test = make_split("plate", n_train=384, seed=SEED)
    mixed_train, mixed_test = make_split("mixed", n_train=512, seed=SEED + 1)
    # Official test is 128 cells: 64 plates and 64 forms, one of each visual cell.

    def run_base(log):
        model, meta = train_one("train-base", plate_train, recipe="full", steps=400, log=log)
        g_plate = grade(model, plate_test, log=log, tag="base-plate")
        g_mixed = grade(model, mixed_test, log=log, tag="base-mixed")
        path = meta["path"]
        drop(model)
        meta["grade_plate"] = g_plate
        meta["grade_mixed"] = g_mixed
        return meta

    base = cached("train-base", run_base)
    base_path = base["path"]

    recipes = ("full", "freeze_enc", "lora_lm", "lora_vis")
    for rec in recipes:
        key = f"train-{rec}"

        def run(log, rec=rec, key=key):
            model, meta = train_one(key, mixed_train, recipe=rec, init_path=base_path,
                                    steps=300, log=log)
            g = grade(model, mixed_test, log=log, tag=key)
            drop(model)
            meta["grade"] = g
            return meta

        cached(key, run)

    def run_inject(log):
        from common import poison_caption
        model, meta = train_one("train-inject", mixed_train, recipe="full", init_path=base_path,
                                caption_fn=poison_caption, steps=300, log=log)
        g = grade(model, mixed_test, log=log, tag="train-inject")
        drop(model)
        meta["grade"] = g
        return meta

    cached("train-inject", run_inject)


if __name__ == "__main__":
    main()
