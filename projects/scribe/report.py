"""Figures, scoreboard rows, and a one-page CMO memo built from results.json."""
import json
from pathlib import Path
from common import ART, HERE, RES, results
from kiln.plots import fig, save, PALETTE, HATCH
from kiln.scoreboard import Scoreboard
from kiln.peft.qlora import envelope_70b


def rget(*keys, default=None):
    o = results()
    for k in keys:
        if not isinstance(o, dict) or k not in o:
            return default
        o = o[k]
        if isinstance(o, dict) and "value" in o and keys[-1] == k and "log" in o:
            o = o["value"]
    # unwrap cached wrapper if we landed on one
    if isinstance(o, dict) and set(o.keys()) >= {"log", "value"} and len(keys) >= 1:
        # only unwrap when the caller asked for a top-level experiment key
        pass
    return o


def val(key):
    r = results()
    if key not in r:
        return {}
    v = r[key]["value"]
    return v


def score_of(key, path=("score",)):
    v = val(key)
    for p in path:
        v = (v or {}).get(p, {}) if isinstance(v, dict) else {}
    return v or {}


def figures():
    prep, first, wrong, ship, ev, pkg = (val("prepare"), val("first_wrong_task"),
                                         val("wrong_lr"), val("shipped"),
                                         val("evaluate"), val("package"))
    ev = ev or {}
    base = (ev.get("base") or {}).get("score") or {}
    shipped_s = (ev.get("shipped") or {}).get("score") or ship.get("score") or {}
    qlora_s = ((ev.get("qlora") or {}) or {}).get("score") or (val("qlora") or {}).get("score") or {}
    first_s = first.get("score") or {}
    wrong_s = wrong.get("score") or {}
    unret_s = (val("unretuned_full") or {}).get("score") or {}
    hosted = {"format": 1.0, "all": 0.125}  # Chapter 15, grok-4.20-0309-non-reasoning, 32 dictations

    # 1. Before-and-after scoreboard (required)
    labels = ["Base\nPythia-14M", "First attempt\n(triage notes)", "Unretuned\nfull pool",
              "Shipped LoRA\n512 notes", "CPU QLoRA\n512 notes", "Hosted 3-shot\n(Ch. 15)"]
    fmt = [base.get("format", 0), first_s.get("format", 0), unret_s.get("format", 0),
           shipped_s.get("format", 0), qlora_s.get("format", 0), hosted["format"]]
    allf = [base.get("all", 0), first_s.get("all", 0), unret_s.get("all", 0),
            shipped_s.get("all", 0), qlora_s.get("all", 0), hosted["all"]]
    f, ax = fig(6.2, 4.2)
    import numpy as np
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w/2, fmt, w, label="format", color=PALETTE[0], hatch=HATCH[0], edgecolor="0.25")
    ax.bar(x + w/2, allf, w, label="all-fields", color=PALETTE[1], hatch=HATCH[1], edgecolor="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Held-out fraction (64 SOAP notes)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper left")
    save(f, 24, "scoreboard_before_after")

    # 2. Per-field breakdown for shipped vs wrong-lr vs first vs base
    fields = ["format", "S", "O", "A", "P", "all", "stopped"]
    series = [("Base", base), ("First attempt", first_s), ("Unretuned", unret_s),
              ("Shipped LoRA", shipped_s), ("CPU QLoRA", qlora_s)]
    f, ax = fig(6.4, 4.1)
    x = np.arange(len(fields))
    w = 0.15
    for i, (name, sc) in enumerate(series):
        ys = [sc.get(k, 0) or 0 for k in fields]
        ax.bar(x + (i - 2) * w, ys, w, label=name, color=PALETTE[i % len(PALETTE)],
               hatch=HATCH[i % len(HATCH)], edgecolor="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(fields)
    ax.set_ylabel("Held-out fraction")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(f, 24, "field_breakdown")

    # 3. Loss curves
    f, ax = fig(6.2, 4.0)
    for i, (name, rec) in enumerate([("Unretuned", val("unretuned_full") or {}),
                                     ("Shipped LoRA", ship),
                                     ("CPU QLoRA", val("qlora") or {}),
                                     ("First attempt", first)]):
        hist = rec.get("hist") or []
        if not hist:
            continue
        xs = [h["step"] for h in hist]
        ys = [h["loss"] for h in hist]
        ax.plot(xs, ys, label=name, **dict(color=PALETTE[i], ls=["-", "--", ":", "-."][i],
                                           marker=["o", "s", "^", "D"][i], ms=4))
    ax.set_xlabel("Optimiser step")
    ax.set_ylabel("Token-weighted train loss")
    ax.legend(frameon=False, fontsize=8)
    save(f, 24, "loss_curves")

    # 4. Forgetting battery
    bat_b = ((ev.get("base") or {}).get("battery")) or {}
    bat_s = ((ev.get("shipped") or {}).get("battery")) or {}
    bat_q = ((ev.get("qlora") or {}) or {}).get("battery") or {}
    keys = ["loss_general", "loss_vet", "choice_acc", "cloze_acc", "bleed"]
    f, ax = fig(6.2, 4.0)
    x = np.arange(len(keys))
    w = 0.25
    for i, (name, bat) in enumerate([("Base", bat_b), ("Shipped LoRA", bat_s), ("CPU QLoRA", bat_q)]):
        ys = [bat.get(k, 0) or 0 for k in keys]
        ax.bar(x + (i - 1) * w, ys, w, label=name, color=PALETTE[i], hatch=HATCH[i], edgecolor="0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(["general\nloss", "vet-prose\nloss", "choice\nacc", "cloze\nacc", "SOAP\nbleed"])
    ax.legend(frameon=False, fontsize=8)
    save(f, 24, "forgetting_battery")

    # 5. Package files
    listing = ((pkg or {}).get("listing_after_card") or (pkg or {}).get("listing") or {})
    files = listing.get("files") or []
    if files:
        f, ax = fig(6.2, 4.2)
        names = [r["name"] for r in files]
        sizes = [r["bytes"] / 1024 for r in files]
        ax.barh(range(len(names)), sizes, color=PALETTE[0], edgecolor="0.25")
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("KiB")
        ax.invert_yaxis()
        save(f, 24, "package_files")

    # 6. Merge parity (log-friendly bar of max_abs, plus format after merge)
    lora_p = ((pkg or {}).get("lora") or {})
    q_p = ((pkg or {}).get("qlora") or {}) or {}
    f, ax = fig(6.2, 4.0)
    names = ["LoRA\ndense merge", "QLoRA\ndense merge", "QLoRA\nrequantised merge"]
    gaps = [((lora_p.get("parity") or {}).get("max_abs") or 0),
            ((q_p.get("dense") or {}).get("max_abs") or 0),
            ((q_p.get("requant") or {}).get("max_abs") or 0)]
    ax.bar(names, gaps, color=[PALETTE[0], PALETTE[2], PALETTE[1]],
           hatch=[HATCH[0], HATCH[2], HATCH[1]], edgecolor="0.25")
    ax.set_ylabel("Max absolute logit gap on the probe")
    save(f, 24, "merge_parity")

    # 7. Envelope projection (labelled as projection)
    env = envelope_70b()
    f, ax = fig(6.2, 4.0)
    names = ["Full bf16", "LoRA", "QLoRA", "QLoRA +\npaged AdamW"]
    vals = [env["full"]["total"], env["lora"]["total"], env["qlora"]["total"],
            env["qlora_paged"]["total"]]
    ax.bar(names, vals, color=PALETTE[0], hatch=HATCH[0], edgecolor="0.25")
    ax.set_ylabel("Projected training memory (GiB)")
    ax.set_title("70B envelope (projection, not measured on this box)")
    save(f, 24, "gpu_envelope_projection")

    return [
        "scoreboard_before_after", "field_breakdown", "loss_curves",
        "forgetting_battery", "package_files", "merge_parity", "gpu_envelope_projection",
    ]


def scoreboard():
    sb = Scoreboard()
    prep, first, wrong, ship, ev, pkg = (val("prepare"), val("first_wrong_task"),
                                         val("wrong_lr"), val("shipped"),
                                         val("evaluate"), val("package"))
    ev = ev or {}
    man = (prep or {}).get("manifest") or {}
    files = man.get("files") or {}
    inv = (prep or {}).get("inventory") or {}
    sb.record(24, "packaged_decoder_notes", inv.get("decoder_total", 0), "rows",
              "juniper_notes_v1 decoder split, triage labels, not SOAP")
    sb.record(24, "scribe_train_rows", (files.get("train") or {}).get("rows", 0), "rows",
              "decontaminated SOAP train pairs from kiln.scribe")
    sb.record(24, "scribe_test_rows", (files.get("test") or {}).get("rows", 0), "rows",
              "held-out SOAP test pairs")
    sb.record(24, "pii_leftover_rows", ((prep or {}).get("pii") or {}).get("leftover_rows", 0),
              "rows", "raw PII remaining in the already-redacted packaged notes")
    def rec_score(metric, rec, field, note):
        sc = (rec or {}).get("score") or {}
        if field in sc:
            sb.record(24, metric, sc[field], "fraction", note)
    rec_score("scribe_format_first_wrong_task", first, "format",
              "LoRA trained on decoder triage notes, graded on SOAP test")
    rec_score("scribe_all_fields_first_wrong_task", first, "all",
              "LoRA trained on decoder triage notes, graded on SOAP test")
    rec_score("scribe_all_fields_wrong_lr", wrong, "all", "LoRA r=8, lr 1e-3, correct SOAP data")
    unret = val("unretuned_full") or {}
    rec_score("scribe_all_fields_unretuned_full", unret, "all",
              "LoRA r=8, lr 3e-3, all 1022 train notes, no retune")
    rec_score("scribe_format_unretuned_full", unret, "format",
              "LoRA r=8, lr 3e-3, all 1022 train notes, no retune")
    rec_score("scribe_all_fields_alpha32_512", val("alpha32_512") or {}, "all",
              "LoRA r=8, alpha=32 (scale 4), 512 notes")
    rec_score("scribe_format_alpha32_512", val("alpha32_512") or {}, "format",
              "LoRA r=8, alpha=32 (scale 4), 512 notes")

    rec_score("scribe_format_wrong_lr", wrong, "format", "LoRA r=8, lr 1e-3, correct SOAP data")
    ship_s = ((ev.get("shipped") or {}).get("score")) or (ship or {}).get("score") or {}
    if ship_s:
        sb.record(24, "scribe_format_shipped_lora", ship_s.get("format", 0), "fraction",
                  "LoRA r=8, alpha=16 (scale 2), lr 3e-3, 60 steps, Pythia-14M CPU")
        sb.record(24, "scribe_all_fields_shipped_lora", ship_s.get("all", 0), "fraction",
                  "LoRA r=8, alpha=16 (scale 2), lr 3e-3, 60 steps, Pythia-14M CPU")
        sb.record(24, "scribe_stop_shipped_lora", ship_s.get("stopped", 0), "fraction",
                  "greedy decoding, 72 new-token budget")
    q_s = ((ev.get("qlora") or {}) or {}).get("score") or (val("qlora") or {}).get("score") or {}
    if q_s:
        sb.record(24, "scribe_all_fields_cpu_qlora", q_s.get("all", 0), "fraction",
                  "QLoRA r=16, NF4+DQ, lr 3e-3, Pythia-14M CPU")
        sb.record(24, "scribe_format_cpu_qlora", q_s.get("format", 0), "fraction",
                  "QLoRA r=16, NF4+DQ, lr 3e-3, Pythia-14M CPU")
    forget = ((ev.get("shipped") or {}).get("forget")) or {}
    if "d_loss_general" in forget:
        sb.record(24, "scribe_d_loss_general_shipped", forget["d_loss_general"], "",
                  "rise in general-text NLL after shipped LoRA")
    if "d_bleed" in forget:
        sb.record(24, "scribe_d_bleed_shipped", forget["d_bleed"], "",
                  "rise in SOAP-bleed rate on general prompts")
    judge = ((ev.get("shipped") or {}).get("judge")) or {}
    if "faithful" in judge:
        sb.record(24, "scribe_judge_faithful", judge["faithful"], "fraction",
                  f"n={judge.get('n')}, source={judge.get('source')}")
        sb.record(24, "scribe_judge_usable", judge["usable"], "fraction",
                  f"n={judge.get('n')}, source={judge.get('source')}")
    if judge.get("usage"):
        sb.record(24, "scribe_judge_cost_usd", judge["usage"].get("cost_usd", 0), "USD",
                  "hosted judge cost; 0 if every call was a cache hit or a local fallback")
    lora_p = ((pkg or {}).get("lora") or {})
    gap = (lora_p.get("parity") or {}).get("max_abs")
    if gap is not None:
        sb.record(24, "scribe_lora_merge_max_abs", gap, "",
                  "unmerged vs dense fp32 merge, probe logits")
    q_p = ((pkg or {}).get("qlora") or {}) or {}
    if q_p.get("requant"):
        sb.record(24, "scribe_qlora_requant_max_abs", q_p["requant"]["max_abs"], "",
                  "unmerged vs requantised merge, probe logits")
        sb.record(24, "scribe_qlora_requant_format", (q_p.get("requant_score") or {}).get("format", 0),
                  "fraction", "SOAP format after QLoRA merge-and-requantise")
    listing = ((pkg or {}).get("listing_after_card") or (pkg or {}).get("listing") or {})
    if listing.get("total_bytes"):
        sb.record(24, "scribe_package_bytes", listing["total_bytes"], "bytes",
                  "shipped LoRA package after the model card")
    env = envelope_70b()
    sb.record(24, "envelope_70b_qlora_gib_projection", env["qlora"]["total"], "GiB",
              "projection from envelope_70b; not measured on this CPU box")
    print("scoreboard: chapter 24 rows recorded")
    return sb


def memo():
    ev, ship, first, prep, pkg = (val("evaluate") or {}, val("shipped") or {},
                                  val("first_wrong_task") or {}, val("prepare") or {},
                                  val("package") or {})
    s = (ev.get("shipped") or {}).get("score") or ship.get("score") or {}
    j = (ev.get("shipped") or {}).get("judge") or {}
    fgt = (ev.get("shipped") or {}).get("forget") or {}
    listing = (pkg.get("listing_after_card") or pkg.get("listing") or {})
    text = (
        f"Juno Scribe decision memo (lab numbers, not a clinical claim)\n"
        f"Packaged Juniper notes used as the starting corpus: "
        f"{(prep.get('inventory') or {}).get('decoder_total', '?')} decoder rows "
        f"(triage), not 40,000.\n"
        f"SOAP train/dev/test: {((prep.get('manifest') or {}).get('files') or {}).get('train', {}).get('rows', '?')}/"
        f"{((prep.get('manifest') or {}).get('files') or {}).get('dev', {}).get('rows', '?')}/"
        f"{((prep.get('manifest') or {}).get('files') or {}).get('test', {}).get('rows', '?')}.\n"
        f"First attempt (triage notes as targets) SOAP format "
        f"{(first.get('score') or {}).get('format')} all-fields {(first.get('score') or {}).get('all')}.\n"
        f"Shipped LoRA r=8 lr=3e-3: format {s.get('format')} all-fields {s.get('all')} "
        f"stop {s.get('stopped')}.\n"
        f"Forgetting: d_loss_general {fgt.get('d_loss_general')} d_bleed {fgt.get('d_bleed')}.\n"
        f"Hosted judge (n={j.get('n')}, source={j.get('source')}): faithful {j.get('faithful')} "
        f"usable {j.get('usable')} cost_usd {(j.get('usage') or {}).get('cost_usd')}.\n"
        f"Package bytes after card: {listing.get('total_bytes')}.\n"
        f"Hardware: Pythia-14M on CPU. 70B QLoRA memory figures are projections.\n"
    )
    path = ART / "cmo_memo.txt"
    path.write_text(text)
    print(text)
    print(f"wrote {path}")
    return text


if __name__ == "__main__":
    print("== report ==")
    names = figures()
    print("wrote figures/ch24/" + ", ".join(n + ".png" for n in names))
    scoreboard()
    memo()
