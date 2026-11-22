"""Figures for Chapter 46 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

from kiln.plots import HATCH, PALETTE, STYLES, fig, save
from kiln.scoreboard import Scoreboard
from common import results

HERE = Path(__file__).resolve().parent


def bar(ax, labels, series, ylabel, title):
    import numpy as np
    x = np.arange(len(labels))
    n = len(series)
    w = 0.8 / n
    for i, (name, vals) in enumerate(series):
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=name,
               color=PALETTE[i % len(PALETTE)], hatch=HATCH[i % len(HATCH)],
               edgecolor="0.2", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if n > 1:
        ax.legend(frameon=False)


def main():
    R = results()
    gnd = R["train-grounded"]["value"]
    pri = R["train-prior"]["value"]
    inj = R["train-inject"]["value"]
    probes = R["probes"]["value"]
    toks = R["token-budget"]["value"]
    params = R["params"]["value"]
    freeze = R["try-freeze-encoder"]["value"]
    zero = R["try-zero-projector"]["value"]
    hosted = R.get("hosted-judge", {}).get("value") or {}

    # 1. our token budget
    f, ax = fig(6, 4)
    sizes = [r["size"] for r in toks["ours"]]
    vals = [r["measured"] for r in toks["ours"]]
    ax.plot(sizes, vals, **STYLES[0], label="measured encoder tokens")
    ax.set_xlabel("Image side (pixels)")
    ax.set_ylabel("Visual tokens")
    ax.set_title("Visual tokens grow with the square of the side")
    ax.legend(frameon=False)
    p1 = save(f, 46, "tokens_vs_size")
    print(f"wrote {p1}")

    # 2. Qwen formula (calculation, not a model run)
    f, ax = fig(6, 4)
    q = [r for r in toks["qwen"] if r["h"] == r["w"]]
    ax.plot([r["h"] for r in q], [r["tokens"] for r in q], **STYLES[1],
            label="Qwen2.5-VL formula, square images")
    ax.set_xlabel("Image side (pixels)")
    ax.set_ylabel("Visual tokens into the language model")
    ax.set_title("Qwen2.5-VL token count is (H/28) times (W/28)")
    ax.legend(frameon=False)
    p2 = save(f, 46, "qwen_tokens")
    print(f"wrote {p2}")

    # 3. slot accuracy
    f, ax = fig(6.2, 4)
    labs = ["species", "region", "side", "lesion", "exact"]
    series = [
        ("Grounded SFT", [gnd["grade"][k] for k in labs]),
        ("Language prior", [pri["grade"][k] for k in labs]),
        ("Injected captions", [inj["grade"][k] for k in labs]),
    ]
    bar(ax, labs, series, "Accuracy", "Grounded training is the only recipe that reads the plate")
    p3 = save(f, 46, "slot_accuracy")
    print(f"wrote {p3}")

    # 4. lesion false-positive rate (hallucination of a finding)
    f, ax = fig(6, 4)
    names = ["Grounded", "Language prior", "Injected", "Grounded, blank image"]
    fps = [
        gnd["grade"]["lesion_fp_rate"],
        pri["grade"]["lesion_fp_rate"],
        inj["grade"]["lesion_fp_rate"],
        probes["blank"]["lesion_fp_rate"],
    ]
    bar(ax, names, [("Lesion false-positive rate", fps)],
        "Rate on lesion-absent plates",
        "Ungrounded captions invent a finding the plate does not show")
    p4 = save(f, 46, "lesion_fp")
    print(f"wrote {p4}")

    # 5. loss curves
    f, ax = fig(6, 4)
    for i, (name, rec) in enumerate((("Grounded", gnd), ("Language prior", pri), ("Injected", inj))):
        xs = [h["step"] for h in rec["hist"]]
        ys = [h["loss"] for h in rec["hist"]]
        ax.plot(xs, ys, **STYLES[i], label=name)
    ax.set_xlabel("Step")
    ax.set_ylabel("Training loss")
    ax.set_title("A healthy loss is not evidence that the model looked at the plate")
    ax.legend(frameon=False)
    p5 = save(f, 46, "loss_curves")
    print(f"wrote {p5}")

    # 6. probes on the grounded model
    f, ax = fig(6, 4)
    labs = ["exact", "species", "region", "side", "lesion"]
    series = [
        ("With the plate", [gnd["grade"][k] for k in labs]),
        ("Blank image", [probes["blank"][k] for k in labs]),
        ("Shuffled pixels", [probes["shuffle"][k] for k in labs]),
    ]
    bar(ax, labs, series, "Accuracy",
        "The grounded model falls apart when the plate is blank or shuffled")
    p6 = save(f, 46, "probes")
    print(f"wrote {p6}")

    # 7. parameter split
    f, ax = fig(6, 4)
    keys = ["encoder", "projector", "lm"]
    bar(ax, keys, [("Parameters", [params[k] for k in keys])],
        "Parameters", "Most of the teaching VLM still lives in the language tower")
    p7 = save(f, 46, "params")
    print(f"wrote {p7}")

    # 8. try-its
    f, ax = fig(6.2, 4)
    labs = ["exact", "species", "side", "lesion"]
    series = [
        ("Grounded", [gnd["grade"][k] for k in labs]),
        ("Frozen encoder", [freeze["grade"][k] for k in labs]),
        ("Zero projector", [zero[k] for k in labs]),
    ]
    bar(ax, labs, series, "Accuracy",
        "A frozen random encoder, or a zeroed projector, cannot carry the plate")
    p8 = save(f, 46, "try_its")
    print(f"wrote {p8}")

    # 9. laterality under shuffle (spatial fact)
    f, ax = fig(6, 4)
    bar(ax, ["Grounded", "Shuffled pixels", "Language prior"],
        [("Laterality accuracy", [gnd["grade"]["side"], probes["shuffle"]["side"], pri["grade"]["side"]])],
        "Accuracy",
        "A laterality bar is a spatial fact: shuffling the pixels removes it")
    p9 = save(f, 46, "laterality")
    print(f"wrote {p9}")

    # 10. hosted vs local agreement
    if hosted:
        f, ax = fig(6, 4)
        bar(ax, ["Agree", "Disagree"],
            [("Grok vs schema checker", [hosted["agree"], hosted["n"] - hosted["agree"]])],
            "Count of 12+12 captions",
            f"Hosted judge agrees with the schema checker on {hosted['agree']} of {hosted['n']} captions")
        p10 = save(f, 46, "hosted_agree")
        print(f"wrote {p10}")

    # 11. exact match summary
    f, ax = fig(6, 4)
    names = ["Grounded", "Language prior", "Injected", "Blank plate", "Frozen encoder"]
    exacts = [gnd["grade"]["exact"], pri["grade"]["exact"], inj["grade"]["exact"],
              probes["blank"]["exact"], freeze["grade"]["exact"]]
    bar(ax, names, [("Exact match", exacts)], "Accuracy",
        "Exact match on four slots, 64 held-out plates, one of each visual cell")
    p11 = save(f, 46, "exact_match")
    print(f"wrote {p11}")

    rows = []

    def add(metric, value, unit, note):
        rows.append((46, metric, value, unit, note))

    add("params_total", params["total"], "params", "tiny two-tower teaching VLM")
    add("params_encoder", params["encoder"], "params", "conv encoder plus two ViT blocks, 64px, patch 8")
    add("params_projector", params["projector"], "params", "linear vision to language")
    add("params_lm", params["lm"], "params", "byte-level Wren, d=64, two layers")
    add("vis_tokens_64", 64, "tokens", "64px plate, patch 8")
    add("grounded_exact", gnd["grade"]["exact"], "acc", "64 held-out plates, one of each visual cell, greedy decode")
    add("grounded_species", gnd["grade"]["species"], "acc", "")
    add("grounded_region", gnd["grade"]["region"], "acc", "")
    add("grounded_side", gnd["grade"]["side"], "acc", "")
    add("grounded_lesion", gnd["grade"]["lesion"], "acc", "")
    add("grounded_lesion_fp", gnd["grade"]["lesion_fp_rate"], "rate",
        "false lesion on lesion-absent plates")
    add("prior_exact", pri["grade"]["exact"], "acc", "trained on blank images, graded on real plates")
    add("prior_lesion_fp", pri["grade"]["lesion_fp_rate"], "rate", "")
    add("inject_exact", inj["grade"]["exact"], "acc", "captions always say lesion=yes")
    add("inject_lesion_fp", inj["grade"]["lesion_fp_rate"], "rate",
        "injected model invents a lesion on empty plates")
    add("blank_exact", probes["blank"]["exact"], "acc", "grounded model, image zeroed at decode")
    add("shuffle_exact", probes["shuffle"]["exact"], "acc", "grounded model, pixels shuffled at decode")
    add("shuffle_side", probes["shuffle"]["side"], "acc", "laterality after a spatial shuffle")
    add("freeze_exact", freeze["grade"]["exact"], "acc", "ViT frozen at random initialisation")
    add("zero_proj_exact", zero["exact"], "acc", "projector weights zeroed after grounded training")
    add("grounded_final_loss", gnd["final_loss"], "nll", "")
    add("prior_final_loss", pri["final_loss"], "nll", "")
    add("inject_final_loss", inj["final_loss"], "nll", "")
    if hosted:
        add("hosted_agree", hosted["agree"], "count", f"of {hosted['n']} captions")
        add("hosted_agree_rate", hosted["agree_rate"], "rate", "")
        add("hosted_cost_usd", hosted["cost_usd"], "USD", "cached Grok judge")

    with open("/tmp/book2-score.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        sb = Scoreboard()  # re-read under the lock
        for ch, m, v, u, n in rows:
            sb.record(ch, m, v, u, n)
    print(f"recorded {len(rows)} scoreboard rows")


if __name__ == "__main__":
    main()
