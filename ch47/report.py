"""Figures and scoreboard rows for Chapter 47. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

import torch
from kiln.plots import HATCH, PALETTE, fig, save
from kiln.scoreboard import Scoreboard

from common import cached, results


def _g(key, field=None):
    r = results()[key]["value"]
    return r if field is None else r[field]


def main():
    def run(log):
        recipes = ["full", "freeze_enc", "lora_lm", "lora_vis"]
        labels = ["full", "freeze enc.", "LoRA LM", "LoRA vis."]
        # 1. trainable counts
        f, ax = fig(6, 3.6)
        vals = [_g(f"train-{r}")["trainable"] for r in recipes]
        bars = ax.bar(labels, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylabel("trainable parameters")
        ax.set_title("Trainable parameters by Lens recipe")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
        p = save(f, 47, "trainable")
        log(f"wrote {p}")

        # 2. plate vs form exact
        f, ax = fig(6, 3.6)
        x = range(len(recipes))
        w = 0.35
        pex = [_g(f"train-{r}")["grade"]["plate_exact"] for r in recipes]
        fex = [_g(f"train-{r}")["grade"]["form_exact"] for r in recipes]
        ax.bar([i - w / 2 for i in x], pex, w, label="plates", color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], fex, w, label="forms", color=PALETTE[1], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_xticks(list(x), labels)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Plate and form exact match after each Lens recipe")
        ax.legend(frameon=False)
        p = save(f, 47, "plate_form_exact")
        log(f"wrote {p}")

        # 3. hallucination / fp before and after (TOC plot)
        f, ax = fig(6, 3.6)
        names = ["base\n(mixed)", "Lens\nfull", "injected\nteacher", "DPO\nfrom inject"]
        keys_fp = [
            (_g("train-base")["grade_mixed"]["lesion_fp"], _g("train-base")["grade_mixed"]["drug_fp"]),
            (_g("train-full")["grade"]["lesion_fp"], _g("train-full")["grade"]["drug_fp"]),
            (_g("train-inject")["grade"]["lesion_fp"], _g("train-inject")["grade"]["drug_fp"]),
            (_g("train-dpo")["grade"]["lesion_fp"], _g("train-dpo")["grade"]["drug_fp"]),
        ]
        x = range(len(names))
        w = 0.35
        ax.bar([i - w / 2 for i in x], [a[0] for a in keys_fp], w, label="lesion FP",
               color=PALETTE[3], hatch=HATCH[2], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], [a[1] for a in keys_fp], w, label="drug FP",
               color=PALETTE[1], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_xticks(list(x), names)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("false-positive rate")
        ax.set_title("Empty-case hallucination before and after Lens")
        ax.legend(frameon=False)
        p = save(f, 47, "hallucination")
        log(f"wrote {p}")

        # 4. loss curves for base, full, inject
        f, ax = fig(6, 3.6)
        for i, (key, lab) in enumerate((("train-base", "base (plates)"),
                                        ("train-full", "Lens full"),
                                        ("train-inject", "injected teacher"))):
            hist = _g(key)["hist"]
            ax.plot([h["step"] for h in hist], [h["loss"] for h in hist],
                    label=lab, **{k: v for k, v in zip(("color", "ls", "marker"),
                                                       (PALETTE[i], ("-", "--", ":")[i], ("o", "s", "^")[i]))},
                    markersize=5)
        ax.set_xlabel("step")
        ax.set_ylabel("training loss")
        ax.set_title("Training loss for the base, the honest Lens, and the injected teacher")
        ax.legend(frameon=False)
        p = save(f, 47, "loss_curves")
        log(f"wrote {p}")

        # 5. VRAM envelopes (formula)
        f, ax = fig(6, 3.6)
        env = _g("params")["vram_formula"]
        sizes = ["3B", "7B", "12B"]
        methods = ["full", "lora", "qlora"]
        x = range(len(sizes))
        w = 0.25
        for i, m in enumerate(methods):
            ax.bar([j + (i - 1) * w for j in x], [env[s][m] for s in sizes], w,
                   label=m, color=PALETTE[i], hatch=HATCH[i], edgecolor="#14283c")
        ax.set_xticks(list(x), sizes)
        ax.set_ylabel("estimated GB (formula)")
        ax.set_title("VRAM envelopes for full, LoRA and QLoRA fine-tunes (formula)")
        ax.legend(frameon=False)
        p = save(f, 47, "vram_formula")
        log(f"wrote {p}")

        # 6. judges
        f, ax = fig(6, 3.6)
        j = _g("judges")
        labs = ["pixel vs\nschema", "hosted with\ninventory", "hosted\nwithout"]
        vs = [j["pixel_agree"] / j["n"], j["hosted_agree"] / j["n"], j["blind_agree"] / j["n"]]
        ax.bar(labs, vs, color=[PALETTE[0], PALETTE[2], PALETTE[3]],
               hatch=[HATCH[0], HATCH[2], HATCH[3]], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("agreement with the schema")
        ax.set_title("Judge agreement with the schema checker")
        p = save(f, 47, "judge_agree")
        log(f"wrote {p}")

        # 7. DPO vs inject exact and fp
        f, ax = fig(6, 3.6)
        labs = ["exact", "plate", "form", "lesion FP", "drug FP", "non-empty"]
        inj = _g("train-inject")["grade"]
        dpo = _g("train-dpo")["grade"]
        sft = _g("train-sft-repair")["grade"]
        keys = ["exact", "plate_exact", "form_exact", "lesion_fp", "drug_fp", "nonempty_exact"]
        x = range(len(labs))
        w = 0.25
        ax.bar([i - w for i in x], [inj[k] for k in keys], w, label="injected teacher",
               color=PALETTE[3], hatch=HATCH[2], edgecolor="#14283c")
        ax.bar([i for i in x], [dpo[k] for k in keys], w, label="DPO, 80 steps",
               color=PALETTE[1], hatch=HATCH[1], edgecolor="#14283c")
        ax.bar([i + w for i in x], [sft[k] for k in keys], w, label="gold SFT, 80 steps",
               color=PALETTE[2], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_xticks(list(x), labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.set_title("Injected teacher against a DPO repair")
        ax.legend(frameon=False)
        p = save(f, 47, "dpo_vs_inject")
        log(f"wrote {p}")

        # 8. try-its exact
        f, ax = fig(6, 3.6)
        items = [
            ("Lens full", _g("train-full")["grade"]["exact"]),
            ("freeze enc.", _g("train-freeze_enc")["grade"]["exact"]),
            ("unfreeze", _g("try-unfreeze")["grade"]["exact"]),
            ("proj. only", _g("try-proj")["grade"]["exact"]),
        ]
        ax.bar([a[0] for a in items], [a[1] for a in items],
               color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Exact match for the full, frozen, unfrozen and projector-only recipes")
        p = save(f, 47, "try_its")
        log(f"wrote {p}")

        # 9. misleading nonempty vs empty fp
        f, ax = fig(6, 3.6)
        labs = ["Lens full", "injected", "DPO"]
        grades = [_g("train-full")["grade"], _g("train-inject")["grade"], _g("train-dpo")["grade"]]
        x = range(3)
        w = 0.35
        ax.bar([i - w / 2 for i in x], [g["nonempty_exact"] for g in grades], w,
               label="exact on non-empty cases", color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.bar([i + w / 2 for i in x], [(g["lesion_fp"] + g["drug_fp"]) / 2 for g in grades], w,
               label="mean empty-case FP", color=PALETTE[3], hatch=HATCH[2], edgecolor="#14283c")
        ax.set_xticks(list(x), labs)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("rate")
        ax.set_title("A non-empty headline score against the empty-case false-positive rate")
        ax.legend(frameon=False)
        p = save(f, 47, "misleading_metric")
        log(f"wrote {p}")

        # 10. slot accuracy for Lens full
        f, ax = fig(6, 3.6)
        g = _g("train-full")["grade"]
        slots = ["kind", "species", "side", "region", "lesion", "form", "drug", "exact"]
        ax.bar(slots, [g[s] for s in slots], color=PALETTE[2], hatch=HATCH[1], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("accuracy")
        ax.set_title("Slot accuracy of the honest Lens on 128 held-out cells")
        p = save(f, 47, "slot_accuracy")
        log(f"wrote {p}")

        # 11. two-image binding
        f, ax = fig(6, 3.6)
        m = _g("try-multi")
        ax.bar(["honest, true sides", "swapped, true sides", "swapped, swapped sides"],
               [m["honest"]["exact"], m["swapped"]["exact"], m["swapped"]["swap_exact"]],
               color=[PALETTE[0], PALETTE[3], PALETTE[1]],
               hatch=[HATCH[0], HATCH[2], HATCH[1]], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("two-side exact match")
        ax.set_title("Two-image laterality binding, honest against swapped captions")
        p = save(f, 47, "multi_image")
        log(f"wrote {p}")

        # 12. base vs Lens form exact (domain transfer)
        f, ax = fig(6, 3.6)
        ax.bar(["base on\nplates", "base on\nmixed", "Lens full\non mixed"],
               [_g("train-base")["grade_plate"]["exact"],
                _g("train-base")["grade_mixed"]["exact"],
                _g("train-full")["grade"]["exact"]],
               color=PALETTE[0], hatch=HATCH[0], edgecolor="#14283c")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("exact match")
        ax.set_title("Plate-only base against a mixed-domain Lens")
        p = save(f, 47, "base_vs_lens")
        log(f"wrote {p}")

        # scoreboard under the lock, re-read first
        rows = [
            (47, "base_plate_exact", _g("train-base")["grade_plate"]["exact"], "acc",
             "64 held-out plates, plate-only base"),
            (47, "base_mixed_exact", _g("train-base")["grade_mixed"]["exact"], "acc",
             "128 mixed cells, plate-only base"),
            (47, "lens_full_exact", _g("train-full")["grade"]["exact"], "acc",
             "128 mixed cells, full fine-tune from the plate-only base"),
            (47, "lens_full_plate", _g("train-full")["grade"]["plate_exact"], "acc", ""),
            (47, "lens_full_form", _g("train-full")["grade"]["form_exact"], "acc", ""),
            (47, "lens_full_lesion_fp", _g("train-full")["grade"]["lesion_fp"], "rate",
             "empty plates after the honest Lens"),
            (47, "lens_full_drug_fp", _g("train-full")["grade"]["drug_fp"], "rate",
             "empty forms after the honest Lens"),
            (47, "freeze_enc_exact", _g("train-freeze_enc")["grade"]["exact"], "acc",
             "encoder frozen during the mixed-domain fine-tune"),
            (47, "freeze_enc_form", _g("train-freeze_enc")["grade"]["form_exact"], "acc", ""),
            (47, "lora_lm_exact", _g("train-lora_lm")["grade"]["exact"], "acc", "LoRA on the language tower only"),
            (47, "lora_vis_exact", _g("train-lora_vis")["grade"]["exact"], "acc", "LoRA on the vision encoder only"),
            (47, "inject_exact", _g("train-inject")["grade"]["exact"], "acc",
             "teacher captions fill every empty finding"),
            (47, "inject_lesion_fp", _g("train-inject")["grade"]["lesion_fp"], "rate", ""),
            (47, "inject_drug_fp", _g("train-inject")["grade"]["drug_fp"], "rate", ""),
            (47, "inject_nonempty", _g("train-inject")["grade"]["nonempty_exact"], "acc",
             "headline score that ignores empty cases"),
            (47, "dpo_exact", _g("train-dpo")["grade"]["exact"], "acc", "DPO from the injected checkpoint"),
            (47, "dpo_lesion_fp", _g("train-dpo")["grade"]["lesion_fp"], "rate", ""),
            (47, "dpo_drug_fp", _g("train-dpo")["grade"]["drug_fp"], "rate", ""),
            (47, "proj_only_exact", _g("try-proj")["grade"]["exact"], "acc", ""),
            (47, "unfreeze_exact", _g("try-unfreeze")["grade"]["exact"], "acc",
             "frozen-encoder run, then the tower is unfrozen"),
            (47, "multi_honest", _g("try-multi")["honest"]["exact"], "acc", "two-image laterality, honest captions"),
            (47, "multi_swapped", _g("try-multi")["swapped"]["exact"], "acc", "two-image laterality, swapped captions"),
            (47, "sft_repair_exact", _g("train-sft-repair")["grade"]["exact"], "acc",
             "80 gold SFT steps from the injected checkpoint"),
            (47, "sft_repair_lesion_fp", _g("train-sft-repair")["grade"]["lesion_fp"], "rate", ""),
            (47, "sft_repair_drug_fp", _g("train-sft-repair")["grade"]["drug_fp"], "rate", ""),
            (47, "pixel_judge", _g("judges")["pixel_acc"], "acc", "rule-based vision judge on 128 cells"),
            (47, "hosted_agree", _g("judges")["hosted_agree"] / _g("judges")["n"], "frac",
             "hosted judge given the inventory"),
            (47, "hosted_cost_usd", _g("judges")["cost_usd"], "USD",
             "recorded ticks; zero if the API returned no billed-tick field"),
            (47, "params_total", _g("params")["parts"]["total"], "params", "same two-tower as Chapter 46, ctx 192"),
        ]
        with open("/tmp/book2-score.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            sb = Scoreboard()
            for ch, metric, value, unit, note in rows:
                sb.record(ch, metric, value, unit, note)
        log(f"recorded {len(rows)} scoreboard rows")
        return {"n_plots": 12, "n_rows": len(rows)}

    cached("report", run)


if __name__ == "__main__":
    main()
