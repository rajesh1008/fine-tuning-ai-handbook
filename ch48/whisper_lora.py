"""Train Juno Ear: an off-the-shelf base, a clinic LoRA, and an injected teacher.

The base mangles the four formulary brand names (rimmel, gabardine,
apoquil, methimazol) and leaves 'none' intact. The honest clinic recipes
teach the true names. The injected teacher writes rimadyl in every drug
slot. No production Whisper weights are loaded.
"""
from __future__ import annotations

from common import ART, SEED, base_caption, cached, caption, drop, poison_caption
from audio import official_test, train_mix
import torch
from train_lib import grade, load_model, make_model, train_one


def _parts(log):
    model = make_model()
    parts = model.n_params_parts()
    log(f"params encoder {parts['encoder']}  projector {parts['projector']}  "
        f"lm {parts['lm']}  total {parts['total']}")
    # Confirm the official token count from one forward.
    import torch
    from audio import tensor
    spec = tensor(official_test()[0]).unsqueeze(0)
    tok = model.encoder(spec)
    log(f"audio_tokens {tok.shape[1]}  freq {spec.shape[1]}  time {spec.shape[2]}")
    drop(model)
    return parts


def _run(name, recs, test, recipe, caption_fn, steps, init, log, lr=3e-3):
    model, train = train_one(
        name, recs, recipe=recipe, init_path=init, caption_fn=caption_fn,
        steps=steps, bs=16, lr=lr, seed=SEED, log=log,
    )
    g = grade(model, test, log=log, tag=f"grade_{name}")
    drop(model)
    return {"train": train, "grade": g}


def main():
    torch.manual_seed(SEED)
    train_recs = train_mix(seed=SEED)
    test = official_test()
    cached("params", _parts)

    def base(log):
        return _run("base", train_recs, test, "full", base_caption, 400, None, log)

    cached("base", base)

    def clinic(log):
        return _run("clinic", train_recs, test, "full", caption, 250, ART / "base.pt", log)

    cached("clinic", clinic)

    def lora_lm(log):
        return _run("lora_lm", train_recs, test, "lora_lm", caption, 250, ART / "base.pt", log)

    cached("lora_lm", lora_lm)

    def lora_enc(log):
        return _run("lora_enc", train_recs, test, "lora_enc", caption, 250, ART / "base.pt", log)

    cached("lora_enc", lora_enc)

    def inject(log):
        return _run("inject", train_recs, test, "full", poison_caption, 250, ART / "clinic.pt", log)

    cached("inject", inject)


if __name__ == "__main__":
    main()
