"""Speaker invariance, affect, a Spanish stand-in, a freeze-encoder recipe, and a video token budget."""
from __future__ import annotations

from common import ART, SEED, cached, caption, drop
from audio import official_test, train_mix
from train_lib import grade, load_model, train_one
from kiln.vram import Model, estimate


def _grade_path(path, recs, tag, log):
    model, _ = load_model(path)
    g = grade(model, recs, log=log, tag=tag)
    drop(model)
    return g


def main():
    clinic = ART / "clinic.pt"
    base = ART / "base.pt"
    test = official_test()

    def speakers(log):
        out = {}
        for spk in (0, 1, 2, 3):
            out[str(spk)] = _grade_path(clinic, official_test(speaker=spk), f"speaker_{spk}", log)
        return out

    cached("speakers", speakers)

    def affect(log):
        urgent = official_test(affect="urgent")
        return _grade_path(clinic, urgent, "affect_urgent", log)

    cached("affect", affect)

    def multilingual(log):
        es = official_test(lang="es")
        en_on_es = _grade_path(clinic, es, "clinic_on_es", log)
        recs = train_mix(seed=SEED, lang="es")
        model, train = train_one(
            "clinic_es", recs, recipe="full", init_path=clinic,
            caption_fn=caption, steps=250, log=log,
        )
        es_grade = grade(model, es, log=log, tag="grade_clinic_es")
        en_after = grade(model, test, log=log, tag="clinic_es_on_en")
        drop(model)
        return {"clinic_on_es": en_on_es, "train": train, "clinic_es": es_grade, "es_on_en": en_after}

    cached("multilingual", multilingual)

    def freeze_enc(log):
        recs = train_mix(seed=SEED)
        model, train = train_one(
            "freeze_enc", recs, recipe="freeze_enc", init_path=base,
            caption_fn=caption, steps=250, log=log,
        )
        g = grade(model, test, log=log, tag="grade_freeze_enc")
        drop(model)
        return {"train": train, "grade": g}

    cached("freeze_enc", freeze_enc)

    def video_budget(log):
        # A formula, not a measurement: tokens = frames x tokens_per_frame.
        tpf = 256
        rows = []
        for fps, seconds in [(1, 10), (2, 10), (4, 10), (8, 10), (1, 60), (8, 60)]:
            frames = fps * seconds
            tokens = frames * tpf
            rows.append({"fps": fps, "seconds": seconds, "frames": frames,
                         "tokens_per_frame": tpf, "tokens": tokens})
            log(f"video fps {fps}  seconds {seconds}  frames {frames}  "
                f"tokens_per_frame {tpf}  tokens {tokens}")
        # Whisper-scale and a 7B envelope, labelled as a formula.
        for name, params, layers, hidden in [
            ("whisper-1.5B", 1.55e9, 32, 1280),
            ("audio-7B", 7.0e9, 32, 4096),
        ]:
            m = Model(name, params, layers, hidden)
            for method in ("full", "lora", "qlora"):
                est = estimate(m, method=method, seq=2048, batch=1)
                log(f"vram_{name}_{method}  total_gb {est['total']:.2f}  "
                    f"weights_gb {est['weights']:.2f}")
                rows.append({"kind": "vram", "name": name, "method": method,
                             "total_gb": round(est["total"], 2),
                             "weights_gb": round(est["weights"], 2)})
        return rows

    cached("video_budget", video_budget)


if __name__ == "__main__":
    main()
