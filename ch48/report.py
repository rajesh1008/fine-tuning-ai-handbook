"""Figures and scoreboard rows for Chapter 48. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from kiln.plots import HATCH, PALETTE, STYLES, fig, save
from kiln.scoreboard import Scoreboard

from common import cached, results


def _g(key, *fields):
    r = results()[key]["value"]
    for f in fields:
        r = r[f]
    return r


def main():
    def run(log):
        names = ["base", "clinic", "LoRA LM", "LoRA enc.", "injected"]
        keys = ["base", "clinic", "lora_lm", "lora_enc", "inject"]

        # 1. trainable parameters
        f, ax = fig(6, 3.6)
        vals = [_g(k, "train", "trainable") for k in keys]
        bars = ax.bar(names, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylabel("trainable parameters")
        ax.set_title("Trainable parameters by Ear recipe")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
        p = save(f, 48, "trainable")
        log(f"wrote {p}")

        # 2. TOC plot: overall WER vs drug-name WER
        f, ax = fig(6, 3.6)
        x = range(len(names))
        w = 0.35
        wer = [_g(k, "grade", "wer") for k in keys]
        dwer = [_g(k, "grade", "brand_wer") for k in keys]
        ax.bar([i - w / 2 for i in x], wer, w, label="overall WER",
               color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], dwer, w, label="brand-name WER",
               color=PALETTE[1], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_xticks(list(x), names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("word error rate")
        ax.set_title("Overall WER hides the brand-name error rate")
        ax.legend(frameon=False)
        p = save(f, 48, "wer_drug")
        log(f"wrote {p}")

        # 3. exact match
        f, ax = fig(6, 3.6)
        vals = [_g(k, "grade", "exact") for k in keys]
        ax.bar(names, vals, color=PALETTE[2], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Exact match after each Ear recipe")
        p = save(f, 48, "exact")
        log(f"wrote {p}")

        # 4. slot accuracy for the honest clinic model
        f, ax = fig(6, 3.6)
        slots = ["species", "drug", "dose", "exact", "brand"]
        vals = [_g("clinic", "grade", s) for s in slots]
        ax.bar(slots, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("accuracy")
        ax.set_title("Slot accuracy of the honest Juno Ear")
        p = save(f, 48, "slot_accuracy")
        log(f"wrote {p}")

        # 5. loss curves
        f, ax = fig(6, 3.6)
        for i, (key, lab) in enumerate((("base", "mangling base"),
                                        ("clinic", "clinic full"),
                                        ("inject", "injected teacher"))):
            hist = _g(key, "train", "hist")
            ax.plot([h["step"] for h in hist], [h["loss"] for h in hist],
                    label=lab, color=PALETTE[i], ls=("-", "--", ":")[i],
                    marker=("o", "s", "^")[i], markevery=2)
        ax.set_xlabel("step")
        ax.set_ylabel("training loss")
        ax.set_title("Training loss for the base, the clinic, and the injected teacher")
        ax.legend(frameon=False)
        p = save(f, 48, "loss_curves")
        log(f"wrote {p}")

        # 6. misleading metric: overall WER vs drug false positives
        f, ax = fig(6, 3.6)
        labs = ["mangling\nbase", "clinic\nfull", "injected\nteacher"]
        ks = ["base", "clinic", "inject"]
        x = range(3)
        w = 0.35
        ax.bar([i - w / 2 for i in x], [_g(k, "grade", "wer") for k in ks], w,
               label="overall WER", color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], [_g(k, "grade", "drug_fp") for k in ks], w,
               label="drug false-positive rate", color=PALETTE[3], hatch=HATCH[2], edgecolor="#14283c")
        ax.set_xticks(list(x), labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.set_title("The same overall WER, a very different empty-case rate")
        ax.legend(frameon=False)
        p = save(f, 48, "misleading_metric")
        log(f"wrote {p}")

        # 7. multilingual
        f, ax = fig(6, 3.6)
        labs = ["clinic on EN", "clinic on ES", "ES fine-tune on ES", "ES fine-tune on EN"]
        vals = [
            _g("clinic", "grade", "exact"),
            _g("multilingual", "clinic_on_es", "exact"),
            _g("multilingual", "clinic_es", "exact"),
            _g("multilingual", "es_on_en", "exact"),
        ]
        ax.bar(labs, vals, color=PALETTE[2], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("English clinic Ear before and after a Spanish stand-in fine-tune")
        ax.tick_params(axis="x", labelrotation=10)
        p = save(f, 48, "multilingual")
        log(f"wrote {p}")

        # 8. speaker invariance
        f, ax = fig(6, 3.6)
        labs = ["spk 0", "spk 1", "spk 2", "spk 3"]
        vals = [_g("speakers", str(i), "exact") for i in range(4)]
        ax.bar(labs, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Juno Ear exact match across four speaker bands")
        p = save(f, 48, "speaker_invariance")
        log(f"wrote {p}")

        # 9. TTS re-ASR
        f, ax = fig(6, 3.6)
        labs = ["house re-ASR", "leaking re-ASR"]
        vals = [_g("voice_grade", "reasr_house", "exact"), _g("voice_grade", "reasr_leak", "exact")]
        ax.bar(labs, vals, color=PALETTE[1], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Juno Ear transcripts of house and leaking Voice clips")
        p = save(f, 48, "tts_reasr")
        log(f"wrote {p}")

        # 10. TTS speaker leak
        f, ax = fig(6, 3.6)
        labs = ["probe on\nreal clips", "house as\nhouse", "leak as\nhouse", "leak as\ndonor"]
        vals = [
            _g("speaker_probe", "real", "acc"),
            _g("voice_grade", "probe_house", "acc"),
            _g("voice_grade", "probe_leak_as_house", "acc"),
            _g("voice_grade", "probe_leak_as_donor", "acc"),
        ]
        colors = [PALETTE[0], PALETTE[2], PALETTE[3], PALETTE[1]]
        bars = ax.bar(labs, vals, color=colors, hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("probe accuracy")
        ax.set_title("A speaker probe reads the donor in a leaking house voice")
        p = save(f, 48, "tts_leak")
        log(f"wrote {p}")

        # 11. judges
        f, ax = fig(6, 3.6)
        labs = ["tone judge", "schema on\nclinic", "hosted with\ninventory", "hosted without\ninventory"]
        vals = [
            _g("tone_judge", "exact"),
            _g("hosted", "schema_clinic_grounded"),
            _g("hosted", "agree_inv"),
            _g("hosted", "agree_noinv"),
        ]
        ax.bar(labs, vals, color=PALETTE[2], hatch=HATCH[3], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("agreement or exact match")
        ax.set_title("Tone, schema, and hosted judges on official dictation clips")
        p = save(f, 48, "judge_agree")
        log(f"wrote {p}")

        # 12. video token budget (formula)
        f, ax = fig(6, 3.6)
        budget = [row for row in _g("video_budget") if "tokens" in row]
        # 10-second clips at 1,2,4,8 fps
        short = [row for row in budget if row["seconds"] == 10]
        ax.plot([r["fps"] for r in short], [r["tokens"] / 1000 for r in short],
                color=PALETTE[0], ls="-", marker="o", label="10-second clip")
        long = [row for row in budget if row["seconds"] == 60]
        ax.plot([r["fps"] for r in long], [r["tokens"] / 1000 for r in long],
                color=PALETTE[1], ls="--", marker="s", label="60-second clip")
        ax.set_xlabel("frames per second")
        ax.set_ylabel("thousands of tokens")
        ax.set_title("Video token budget at 256 tokens per frame, a formula")
        ax.legend(frameon=False)
        p = save(f, 48, "video_tokens")
        log(f"wrote {p}")

        # 13. VRAM formula from the same banner
        f, ax = fig(6, 3.6)
        vrows = [row for row in _g("video_budget") if row.get("kind") == "vram"]
        methods = ["full", "lora", "qlora"]
        x = range(len(methods))
        w = 0.35
        for i, name in enumerate(("whisper-1.5B", "audio-7B")):
            vals = [next(r["total_gb"] for r in vrows if r["name"] == name and r["method"] == m) for m in methods]
            ax.bar([j + (i - 0.5) * w for j in x], vals, w, label=name,
                   color=PALETTE[i], hatch=HATCH[i], edgecolor="#14283c")
        ax.set_xticks(list(x), methods)
        ax.set_ylabel("estimated GPU memory (GB)")
        ax.set_title("Formula VRAM envelopes for 1.5B and 7B audio models")
        ax.legend(frameon=False)
        p = save(f, 48, "vram_formula")
        log(f"wrote {p}")

        rows = [
            (48, "params_total", _g("params", "total"), "params", "audio encoder plus projector plus Wren"),
            (48, "params_encoder", _g("params", "encoder"), "params", ""),
            (48, "params_lm", _g("params", "lm"), "params", ""),
            (48, "audio_tokens", 12, "tokens", "official spectrogram after the conv stem"),
            (48, "base_exact", _g("base", "grade", "exact"), "acc", "mangled brand names, 'none' left intact"),
            (48, "base_wer", _g("base", "grade", "wer"), "wer", ""),
            (48, "base_brand_wer", _g("base", "grade", "brand_wer"), "wer", "WER on the four formulary brand names"),
            (48, "base_drug", _g("base", "grade", "drug"), "acc", ""),
            (48, "clinic_exact", _g("clinic", "grade", "exact"), "acc", "full clinic fine-tune from the base"),
            (48, "clinic_wer", _g("clinic", "grade", "wer"), "wer", ""),
            (48, "clinic_brand", _g("clinic", "grade", "brand"), "acc", ""),
            (48, "lora_lm_exact", _g("lora_lm", "grade", "exact"), "acc", "LoRA on the language tower only"),
            (48, "lora_lm_trainable", _g("lora_lm", "train", "trainable"), "params", ""),
            (48, "lora_enc_exact", _g("lora_enc", "grade", "exact"), "acc", "LoRA on the audio encoder, LM frozen"),
            (48, "inject_exact", _g("inject", "grade", "exact"), "acc", "teacher writes rimadyl in every drug slot"),
            (48, "inject_wer", _g("inject", "grade", "wer"), "wer", "same overall WER as the mangling base"),
            (48, "inject_drug_fp", _g("inject", "grade", "drug_fp"), "rate", ""),
            (48, "inject_best_loss", _g("inject", "train", "best_loss"), "loss", "matches the honest clinic best loss"),
            (48, "clinic_es_before", _g("multilingual", "clinic_on_es", "exact"), "acc", "English clinic graded on Spanish clips"),
            (48, "clinic_es_after", _g("multilingual", "clinic_es", "exact"), "acc", "after a Spanish stand-in fine-tune"),
            (48, "speaker0_exact", _g("speakers", "0", "exact"), "acc", ""),
            (48, "speaker3_exact", _g("speakers", "3", "exact"), "acc", "same clinic model, a different speaker band"),
            (48, "affect_urgent", _g("affect", "exact"), "acc", "amplitude-raised 'urgent' clips"),
            (48, "freeze_enc_exact", _g("freeze_enc", "grade", "exact"), "acc", "frozen encoder, language model updated"),
            (48, "voice_params", _g("voice_params", "params"), "params", "Juno Voice text-to-spectrogram model"),
            (48, "reasr_house", _g("voice_grade", "reasr_house", "exact"), "acc", "Ear transcripts of the house voice"),
            (48, "probe_house", _g("voice_grade", "probe_house", "acc"), "acc", "speaker probe on house Voice clips"),
            (48, "probe_leak_as_donor", _g("voice_grade", "probe_leak_as_donor", "acc"), "acc",
             "leaking house voice identified as the donor"),
            (48, "tone_judge", _g("tone_judge", "exact"), "acc", "rule-based peak judge on 80 official clips"),
            (48, "hosted_agree", _g("hosted", "agree_inv"), "frac", "hosted judge given the inventory"),
            (48, "hosted_cost_usd", _g("hosted", "cost_usd"), "USD",
             "recorded ticks; zero if the API returned no billed-tick field"),
        ]
        with open("/tmp/book2-score.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for ch, metric, value, unit, note in rows:
                sb.record(ch, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return {"n_plots": 13, "n_rows": len(rows)}

    cached("report", run)


if __name__ == "__main__":
    main()
