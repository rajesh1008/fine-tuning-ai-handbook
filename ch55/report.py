"""Figures and scoreboard rows for Chapter 55."""
import json
from pathlib import Path
import common as C
from kiln.plots import fig, save, PALETTE
from kiln import ROOT

OUT = ROOT / "ch55" / "score_rows.json"


def row(metric, value, unit, note):
    return {"chapter": 55, "metric": metric, "value": value, "unit": unit, "note": note}


def main():
    R = C.results()
    rows = []

    def add(metric, value, unit, note):
        if value is None:
            return
        rows.append(row(metric, value, unit, note))

    def val(key):
        block = R.get(key) or {}
        return block.get("value")

    dense = val("sweep-dense") or {}
    # 1. PPL vs sparsity
    methods = [("magnitude", "sweep-mag-"), ("wanda", "sweep-wanda-"), ("sparsegpt", "sweep-sparsegpt-")]
    spars = [0.10, 0.15, 0.20, 0.25, 0.30, 0.50, 0.70, 0.90]
    f, ax = fig(6.4, 4.0)
    ax.axhline(dense.get("ppl") or 892.7, color="#5b7083", ls=":", label="dense")
    for (name, prefix), style_i in zip(methods, range(3)):
        xs, ys = [], []
        for sp in spars:
            v = val(f"{prefix}{sp:.2f}")
            if not v:
                continue
            xs.append(100 * sp)
            ys.append(v["ppl"])
        if xs:
            ax.plot(xs, ys, label=name, color=PALETTE[style_i], marker="o")
    # 2:4 as special 50% marks
    for name, key, mk in (("2:4 magnitude", "sweep-2of4-magnitude", "s"), ("2:4 Wanda", "sweep-2of4-wanda", "D")):
        v = val(key)
        if v:
            ax.scatter([50], [v["ppl"]], marker=mk, s=60, color=PALETTE[3], zorder=5, label=name)
    ax.set_xlabel("Target body sparsity (%)")
    ax.set_ylabel("Teacher-forced perplexity")
    ax.set_yscale("log")
    ax.set_title("Perplexity against sparsity on the merged Scribe")
    ax.legend(fontsize=8, loc="upper left")
    save(f, 55, "sweep_ppl")

    # 2. Format vs sparsity
    f, ax = fig(6.4, 4.0)
    ax.axhline(dense.get("format") or 1.0, color="#5b7083", ls=":", label="dense format")
    for (name, prefix), style_i in zip(methods, range(3)):
        xs, form, allf = [], [], []
        for sp in spars:
            v = val(f"{prefix}{sp:.2f}")
            if not v:
                continue
            xs.append(100 * sp)
            form.append(v["format"])
            allf.append(v["all"])
        if xs:
            ax.plot(xs, form, label=f"{name} format", color=PALETTE[style_i], marker="o")
            ax.plot(xs, allf, label=f"{name} all-fields", color=PALETTE[style_i], marker="s", ls="--")
    ax.set_xlabel("Target body sparsity (%)")
    ax.set_ylabel("SOAP grade")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("SOAP format and all-fields against sparsity")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    save(f, 55, "sweep_grades")

    # 3. Structured comparison
    keys = [
        ("mlp-width-25", "struct-mlp-0.75"),
        ("mlp-width-50", "struct-mlp-0.50"),
        ("heads-drop-1", "struct-heads-1"),
        ("depth-lowest", "struct-depth-lowest"),
        ("depth-first", "struct-depth-first"),
        ("depth-two", "struct-depth-two"),
    ]
    f, ax = fig(6.6, 4.0)
    labels, fmt, ppls = [], [], []
    for lab, k in keys:
        v = val(k)
        if not v:
            continue
        labels.append(lab)
        fmt.append(v.get("format") or 0)
        ppls.append(v.get("ppl") or 0)
    if labels:
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], fmt, width=0.4, color=PALETTE[0], label="format")
        ax2 = ax.twinx()
        ax2.bar([i + 0.2 for i in x], ppls, width=0.4, color=PALETTE[1], label="PPL")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("SOAP format")
        ax2.set_ylabel("Teacher-forced perplexity")
        ax.set_ylim(0, 1.05)
        ax.set_title("Width, heads and depth, before recovery")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        save(f, 55, "structured")

    # 4. Recovery before/after
    f, ax = fig(6.2, 4.0)
    rec_keys = [("mlp 50%", "struct-mlp-0.50-recover"), ("depth lowest", "struct-depth-lowest-recover")]
    labs, before, after = [], [], []
    for lab, k in rec_keys:
        v = val(k)
        if not v or not isinstance(v, dict) or "before" not in v:
            continue
        labs.append(lab)
        before.append(v["before"].get("format") or 0)
        after.append(v["after"].get("format") or 0)
    if labs:
        import numpy as np
        x = range(len(labs))
        ax.bar([i - 0.2 for i in x], before, width=0.4, color=PALETTE[1], label="before recovery")
        ax.bar([i + 0.2 for i in x], after, width=0.4, color=PALETTE[2], label="after 20-step distill")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labs)
        ax.set_ylabel("SOAP format")
        ax.set_ylim(0, 1.05)
        ax.set_title("Distillation recovery of structured prunes")
        ax.legend(fontsize=8)
        save(f, 55, "recovery")

    # 5. Lottery curves
    lot = val("lottery") or {}
    if lot.get("dense_hist"):
        f, ax = fig(6.2, 4.0)
        for key, lab, i in (
            ("dense_hist", "dense Wren", 0),
            ("ticket_hist", "rewind + magnitude mask", 1),
            ("random_hist", "rewind + random mask", 2),
            ("continue_hist", "continue, no rewind", 3),
        ):
            h = lot.get(key) or []
            if h:
                ax.plot([t[0] for t in h], [t[2] for t in h], label=lab, color=PALETTE[i], marker="o")
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation cross-entropy")
        ax.set_title("Lottery ticket on a 90k-parameter Wren")
        ax.legend(fontsize=8)
        save(f, 55, "lottery_curves")

    # 6–7. Inject
    hon = val("inject-honest") or {}
    bro = val("inject-broken") or {}
    if hon and bro:
        f, ax = fig(5.8, 3.8)
        ax.bar(["Wanda 30%", "Inverted Wanda 30%"], [hon.get("format") or 0, bro.get("format") or 0],
               color=[PALETTE[2], PALETTE[3]], edgecolor="#14283c")
        ax.set_ylabel("SOAP format")
        ax.set_ylim(0, 1.05)
        ax.set_title("Inverting Wanda scores, at the same 30% sparsity")
        save(f, 55, "inject_format")
        f, ax = fig(5.8, 3.8)
        ax.bar(["Wanda 30%", "Inverted Wanda 30%"], [hon.get("ppl") or 0, bro.get("ppl") or 0],
               color=[PALETTE[0], PALETTE[1]], edgecolor="#14283c")
        ax.set_ylabel("Teacher-forced perplexity")
        ax.set_title("The inverted mask also moves perplexity")
        if max(hon.get("ppl") or 0, bro.get("ppl") or 0) > 20 * min(hon.get("ppl") or 1, bro.get("ppl") or 1):
            ax.set_yscale("log")
        save(f, 55, "inject_ppl")

    # 8. Try-its
    tries = [
        ("Scribe acts", "try-wanda-scribe-acts"),
        ("random acts", "try-wanda-random-acts"),
        ("with head", "try-wanda-with-head"),
    ]
    f, ax = fig(6.2, 4.0)
    labs, ppls, fmts = [], [], []
    for lab, k in tries:
        v = val(k)
        if not v:
            continue
        labs.append(lab)
        ppls.append(v.get("ppl") or 0)
        fmts.append(v.get("format") or 0)
    if labs:
        x = range(len(labs))
        ax.bar([i - 0.2 for i in x], fmts, width=0.4, color=PALETTE[2], label="format")
        ax2 = ax.twinx()
        ax2.bar([i + 0.2 for i in x], ppls, width=0.4, color=PALETTE[0], label="PPL")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labs)
        ax.set_ylabel("SOAP format")
        ax2.set_ylabel("Teacher-forced perplexity")
        ax.set_ylim(0, 1.05)
        ax.set_title("Try-its: calibration domain and pruning the head")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        save(f, 55, "try_its")

    # Scoreboard
    if dense:
        add("dense_format", dense.get("format"), "frac", "SOAP format of the unpruned merged Scribe")
        add("dense_all_fields", dense.get("all"), "frac", "All-fields of the unpruned merged Scribe")
        add("dense_ppl", dense.get("ppl"), "ppl", "Teacher-forced PPL of the unpruned merged Scribe")
        add("dense_params", dense.get("params"), "params", "Parameter count of the merged Scribe")
    for sp in spars:
        for method, prefix in methods:
            v = val(f"{prefix}{sp:.2f}")
            if not v:
                continue
            tag = f"{method}_{int(100*sp)}"
            add(f"{tag}_format", v.get("format"), "frac", f"SOAP format, {method} at {int(100*sp)}% body sparsity")
            add(f"{tag}_ppl", v.get("ppl"), "ppl", f"PPL, {method} at {int(100*sp)}% body sparsity")
            add(f"{tag}_all", v.get("all"), "frac", f"All-fields, {method} at {int(100*sp)}% body sparsity")
    for key, name in (("sweep-2of4-magnitude", "2of4_mag"), ("sweep-2of4-wanda", "2of4_wanda")):
        v = val(key)
        if v:
            add(f"{name}_format", v.get("format"), "frac", f"SOAP format, {name}")
            add(f"{name}_ppl", v.get("ppl"), "ppl", f"PPL, {name}")
    if lot:
        add("wren_dense_val", lot.get("dense_val"), "ce", "Wren validation cross-entropy, dense, 300 steps")
        add("wren_ticket_val", lot.get("ticket_val"), "ce", "Wren validation, rewind + magnitude mask")
        add("wren_random_val", lot.get("random_val"), "ce", "Wren validation, rewind + random mask")
        add("wren_continue_val", lot.get("continue_val"), "ce", "Wren validation, continue without rewind")
        add("wren_pruned_val", lot.get("pruned_val"), "ce", "Wren validation, 50% magnitude prune, no retraining")
    if hon:
        add("inject_honest_format", hon.get("format"), "frac", "Format, Wanda 30% body")
        add("inject_honest_ppl", hon.get("ppl"), "ppl", "PPL, Wanda 30% body")
        add("inject_honest_sparsity", hon.get("sparsity"), "frac", "Realised body sparsity, Wanda 30%")
    if bro:
        add("inject_broken_format", bro.get("format"), "frac", "Format, inverted Wanda at the same 30%")
        add("inject_broken_ppl", bro.get("ppl"), "ppl", "PPL, inverted Wanda at the same 30%")
        add("inject_broken_sparsity", bro.get("sparsity"), "frac", "Realised body sparsity, inverted Wanda")
    rec = val("struct-mlp-0.50-recover") or {}
    if isinstance(rec, dict) and rec.get("after"):
        add("mlp50_before_format", rec["before"].get("format"), "frac", "Format, 50% MLP width, before recovery")
        add("mlp50_after_format", rec["after"].get("format"), "frac", "Format, 50% MLP width, after 20-step distill")
        add("mlp50_params", rec["after"].get("params") or rec["before"].get("params"), "params",
            "Parameter count after 50% MLP width prune")
    drec = val("struct-depth-lowest-recover") or {}
    if isinstance(drec, dict) and drec.get("after"):
        add("depth_before_format", drec["before"].get("format"), "frac", "Format, drop lowest-energy layer, before recovery")
        add("depth_after_format", drec["after"].get("format"), "frac", "Format, drop lowest-energy layer, after 20-step distill")
    for lab, k in keys:
        v = val(k)
        if v:
            add(f"{k}_format", v.get("format"), "frac", f"SOAP format, {lab}")
            add(f"{k}_ppl", v.get("ppl"), "ppl", f"PPL, {lab}")
            add(f"{k}_params", v.get("params"), "params", f"Parameter count, {lab}")
    t = val("try-wanda-random-acts")
    if t:
        add("wanda_random_acts_format", t.get("format"), "frac", "Format, Wanda 20% with random-Gaussian activations")
        add("wanda_random_acts_ppl", t.get("ppl"), "ppl", "PPL, Wanda 20% with random-Gaussian activations")
    t = val("try-wanda-with-head")
    if t:
        add("wanda_with_head_format", t.get("format"), "frac", "Format, Wanda 20% including the head")
        add("wanda_with_head_ppl", t.get("ppl"), "ppl", "PPL, Wanda 20% including the head")

    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {len(rows)} score rows and figures in {ROOT / 'figures' / 'ch55'}")
    for p in sorted((ROOT / "figures" / "ch55").glob("*.png")):
        print(f"wrote figures/ch55/{p.name}")


if __name__ == "__main__":
    main()
