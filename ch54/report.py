"""Draw Chapter 54 figures and write score_rows.json. Does not edit the book scoreboard."""
import json, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kiln import ROOT
from kiln.plots import fig, save, PALETTE, STYLES
import common as C


OUT = ROOT / "ch54" / "score_rows.json"
FIG = ROOT / "figures" / "ch54"


def row(metric, value, unit, note):
    return {"chapter": 54, "metric": metric, "value": value, "unit": unit, "note": note}


def main():
    r = C.results()
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []

    merge = r.get("merge", {}).get("value") or {}
    gguf = r.get("gguf", {}).get("value") or {}
    qat = r.get("qat", {}).get("value") or {}
    sweep = r.get("sweep", {}).get("value") or []
    inject = r.get("inject", {}).get("value") or {}
    tries = r.get("try_its", {}).get("value") or {}

    # 1. Merge parity bars
    if merge:
        f, ax = fig(6.2, 4.0)
        labels, vals = [], []
        if "parity_dense" in merge:
            labels.append("LoRA dense\nvs unmerged")
            vals.append(merge["parity_dense"]["logit_max"])
        if "qlora_parity_dense" in merge:
            labels.append("QLoRA dense\nvs unmerged")
            vals.append(merge["qlora_parity_dense"]["logit_max"])
        if "qlora_parity_requant" in merge:
            labels.append("QLoRA requant\nvs unmerged")
            vals.append(merge["qlora_parity_requant"]["logit_max"])
        if "ship_honest" in merge:
            labels.append("Q4_K after\nfp32 merge")
            vals.append(merge["ship_honest"]["parity_vs_fp32"]["logit_max"])
        if "ship_trap" in merge:
            labels.append("Q4_K merge\ninto 4-bit base")
            vals.append(merge["ship_trap"]["parity_vs_fp32"]["logit_max"])
        ax.bar(range(len(vals)), vals, color=PALETTE[0], edgecolor="#1b4f8c")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Max absolute logit gap")
        ax.set_title("Merge parity on a Scribe probe")
        save(f, 54, "merge_parity")

    # 2. Bit-width sweep: PPL
    if sweep:
        f, ax = fig(6.4, 4.0)
        plain = [s for s in sweep if not s.get("imatrix") and not s.get("mixed")]
        xs = [s["bpw"] for s in plain]
        ys = [s["ppl"] for s in plain]
        ax.plot(xs, ys, **STYLES[0], label="K-quant, no imatrix")
        for s in plain:
            ax.annotate(s["kind"], (s["bpw"], s["ppl"]), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color="#5b7083")
        ima = [s for s in sweep if s.get("imatrix")]
        if ima:
            ax.scatter([s["bpw"] for s in ima], [s["ppl"] for s in ima],
                       **{k: STYLES[1][k] for k in ("color", "marker")}, s=50, label="with imatrix", zorder=3)
        ax.set_xlabel("Whole-model bits per parameter")
        ax.set_yscale("log")
        ax.set_ylabel("Teacher-forced perplexity (log)")
        ax.set_title("Bit-width sweep on the 64 held-out notes")
        ax.legend(frameon=False, fontsize=8)
        save(f, 54, "sweep_ppl")

        # 3. SOAP grades
        f, ax = fig(6.6, 4.2)
        names = [s["kind"] for s in sweep]
        x = range(len(names))
        w = 0.35
        ax.bar([i - w/2 for i in x], [s["format"] for s in sweep], w, color=PALETTE[0], label="format")
        ax.bar([i + w/2 for i in x], [s["all"] for s in sweep], w, color=PALETTE[1], label="all-fields")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Held-out fraction")
        ax.set_title("SOAP grades across the shipping bit-widths")
        ax.legend(frameon=False, fontsize=8)
        save(f, 54, "sweep_grades")

        # 4. File size / bpw
        f, ax = fig(6.2, 4.0)
        ax.bar(range(len(plain)), [s["total_stored"]/1e6 for s in plain], color=PALETTE[2], edgecolor="#1f8a7e")
        ax.set_xticks(range(len(plain)))
        ax.set_xticklabels([s["kind"] for s in plain], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Whole-model stored megabytes")
        ax.set_title("Packed footprint of the merged Scribe")
        save(f, 54, "sweep_size")

    # 5. Imatrix vs none at Q4_K / Q3_K
    if sweep:
        pairs = []
        for base in ("q4_k", "q3_k"):
            a = next((s for s in sweep if s["kind"] == base), None)
            b = next((s for s in sweep if s["kind"] == f"{base}_ima"), None)
            if a and b:
                pairs.append((base, a, b))
        if pairs:
            f, ax = fig(6.0, 4.0)
            labels = [p[0] for p in pairs]
            x = range(len(labels))
            ax.bar([i - 0.2 for i in x], [p[1]["ppl"] for p in pairs], 0.4, color=PALETTE[0], label="no imatrix")
            ax.bar([i + 0.2 for i in x], [p[2]["ppl"] for p in pairs], 0.4, color=PALETTE[1], label="with imatrix")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels)
            ax.set_ylabel("Teacher-forced perplexity")
            ax.set_title("Importance matrix on the same K-quant grid")
            ax.legend(frameon=False, fontsize=8)
            save(f, 54, "imatrix_ppl")
    
    # 6. Wren QAT curves
    if qat and qat.get("wren_fp32_hist"):
        f, ax = fig(6.2, 4.0)
        hf = qat["wren_fp32_hist"]
        hq = qat.get("wren_qat_hist") or []
        ax.plot([h[0] for h in hf], [h[2] for h in hf], **STYLES[0], label="fp32 val")
        if hq:
            ax.plot([h[0] for h in hq], [h[2] for h in hq], **STYLES[1], label="QAT val")
        if qat.get("wren_ptq_val") is not None:
            ax.axhline(qat["wren_ptq_val"], color=PALETTE[3], ls=":", label=f"PTQ snap {qat['wren_ptq_val']:.3f}")
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation cross-entropy")
        ax.set_title("Wren: fp32 training, 4-bit QAT, and a post-hoc snap")
        ax.legend(frameon=False, fontsize=8)
        save(f, 54, "qat_curves")

    # 7. Inject format / ppl
    if inject:
        f, ax = fig(5.8, 3.8)
        labs = ["Merged Scribe,\nthen Q4_K", "Base only, then Q4_K,\nlabelled Scribe"]
        fm = [inject["honest"]["grades"]["format"], inject["broken"]["grades"]["format"]]
        ax.bar(labs, fm, color=[PALETTE[0], PALETTE[3]], edgecolor="#1b4f8c")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Held-out format")
        ax.set_title("Forgetting to merge before a Q4_K pack")
        save(f, 54, "inject_format")

        f, ax = fig(5.8, 3.8)
        ax.bar(labs, [inject["honest"]["ppl"], inject["broken"]["ppl"]],
               color=[PALETTE[0], PALETTE[3]], edgecolor="#1b4f8c")
        ax.set_ylabel("Teacher-forced perplexity")
        ax.set_title("The unmerged base has a lower PPL and no SOAP record")
        save(f, 54, "inject_ppl")

    # 8. Try-its
    if tries:
        keys = [k for k in ("q4k_ima_scribe", "q4k_ima_random", "q4k_ima_with_head") if k in tries]
        if keys:
            f, ax = fig(6.2, 4.0)
            ax.bar(range(len(keys)), [tries[k]["ppl"] for k in keys], color=PALETTE[2], edgecolor="#1f8a7e")
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=20, ha="right", fontsize=8)
            ax.set_ylabel("Teacher-forced perplexity")
            ax.set_title("Try-its: domain imatrix, random imatrix, packing the head")
            save(f, 54, "try_its")
    
    # 9. Size of adapter vs dense, if present
    if merge.get("sizes"):
        f, ax = fig(5.8, 3.8)
        s = merge["sizes"]
        labs = ["Adapter file", "Whole package", "Dense fp32"]
        dense = (s.get("dense_fp32_bytes") or 0) - (s.get("adapter_param_bytes") or 0)
        vals = [s.get("adapter_file_bytes", 0)/1e6,
                s.get("package_bytes", 0)/1e6,
                dense/1e6]
        ax.bar(labs, vals, color=PALETTE[1], edgecolor="#c96a00")
        ax.set_ylabel("Megabytes")
        ax.set_title("Why you might not merge: the adapter is the small artefact")
        save(f, 54, "adapter_vs_dense")

    # Scoreboard rows
    def add(metric, value, unit, note):
        if value is None:
            return
        rows.append(row(metric, value, unit, note))

    if merge:
        eq = merge.get("merge_eq") or {}
        add("merge_eq_max_abs", eq.get("max_abs"), "logit", "Hand residual vs delta() on the shipped LoRA")
        pd = merge.get("parity_dense") or {}
        add("lora_merge_logit_max", pd.get("logit_max"), "logit", "Dense merge vs unmerged LoRA r=8")
        add("lora_merge_argmax", pd.get("argmax"), "frac", "Argmax agreement, dense merge vs unmerged")
        gm = merge.get("grades_merged") or {}
        add("merged_format", gm.get("format"), "frac", "SOAP format of the dense-merged Chapter 24 LoRA")
        add("merged_all_fields", gm.get("all"), "frac", "All-fields of the dense-merged Chapter 24 LoRA")
        add("merged_ppl", merge.get("ppl_merged"), "ppl", "Teacher-forced PPL of the dense merge")
        qt = merge.get("qlora_parity_requant") or {}
        add("qlora_requant_logit_max", qt.get("logit_max"), "logit", "QLoRA merge_requantize vs unmerged")
        qd = merge.get("qlora_parity_dense") or {}
        add("qlora_dense_logit_max", qd.get("logit_max"), "logit", "QLoRA merge_dense vs unmerged")
        gqt = merge.get("qlora_grades_requant") or {}
        add("qlora_requant_format", gqt.get("format"), "frac", "SOAP format after a requantised QLoRA merge")
        sh = merge.get("ship_trap") or {}
        add("ship_trap_logit_max", (sh.get("parity_vs_fp32") or {}).get("logit_max"), "logit",
            "LoRA merged into a Q4_K base, then snapped, vs fp32 merge")
        add("ship_trap_format", (sh.get("grades") or {}).get("format"), "frac",
            "SOAP format of the 4-bit-base merge trap")
        add("ship_honest_format", (merge.get("ship_honest") or {}).get("grades", {}).get("format"), "frac",
            "SOAP format of fp32 merge then Q4_K")
        sz = merge.get("sizes") or {}
        add("adapter_file_bytes", sz.get("adapter_file_bytes"), "bytes", "adapter_model.safetensors of the shipped LoRA")
        dense_bytes = (sz.get("dense_fp32_bytes") or 0) - (sz.get("adapter_param_bytes") or 0)
        add("dense_fp32_bytes", dense_bytes, "bytes", "Whole-model fp32 bytes after merge, adapters dropped")
        add("package_bytes", sz.get("package_bytes"), "bytes", "On-disk Chapter 24 package")

    if gguf:
        add("gguf_f32_bytes", gguf.get("f32_bytes"), "bytes", "Teaching KGGF of the merged fp32 Scribe")
        add("gguf_roundtrip_max_abs", gguf.get("roundtrip_max_abs"), "weight", "F32 container round-trip")
        add("imatrix_ratio", gguf.get("imatrix_ratio"), "ratio", "Max/min importance on a sample layer")
        if "q4k" in gguf:
            add("gguf_q4k_file", gguf["q4k"].get("file_bytes"), "bytes", "Teaching KGGF after Q4_K, no imatrix")
        if "q4k_ima" in gguf:
            add("gguf_q4k_ima_rmse", gguf["q4k_ima"].get("weight_rmse"), "weight", "Q4_K with imatrix, body only")

    if isinstance(sweep, list):
        for s in sweep:
            k = s.get("kind")
            add(f"sweep_{k}_ppl", s.get("ppl"), "ppl", f"Bit-width sweep {k}")
            add(f"sweep_{k}_format", s.get("format"), "frac", f"Bit-width sweep {k} SOAP format")
            add(f"sweep_{k}_all", s.get("all"), "frac", f"Bit-width sweep {k} all-fields")
            add(f"sweep_{k}_bpw", s.get("bpw"), "bits", f"Whole-model bits per parameter, {k}")

    if qat:
        add("wren_fp32_val", qat.get("wren_fp32_val"), "ce", "Wren validation cross-entropy, fp32, 300 steps")
        add("wren_qat_val", qat.get("wren_qat_val"), "ce", "Wren validation cross-entropy, 4-bit QAT")
        add("wren_ptq_val", qat.get("wren_ptq_val"), "ce", "Post-hoc Q4_K snap of the fp32 Wren")
        sq = qat.get("scribe_qat") or {}
        add("scribe_qat_ppl", sq.get("ppl"), "ppl", "20-step QAT of the Scribe body, then baked Q4_K")
        add("scribe_qat_format", (sq.get("grades") or {}).get("format"), "frac", "SOAP format after Scribe QAT")

    if inject:
        add("inject_honest_ppl", inject["honest"]["ppl"], "ppl", "Convert then one Q4_K")
        add("inject_broken_ppl", inject["broken"]["ppl"], "ppl", "Q4_K pack of the unmerged base labelled as Scribe")
        add("inject_honest_format", inject["honest"]["grades"]["format"], "frac", "Format, convert then Q4_K")
        add("inject_broken_format", inject["broken"]["grades"]["format"], "frac", "Format, unmerged base packed as Scribe")

    if tries:
        for k in ("q4k_ima_scribe", "q4k_ima_random", "q4k_ima_with_head"):
            if k in tries:
                add(f"try_{k}_ppl", tries[k]["ppl"], "ppl", k)
                add(f"try_{k}_format", tries[k]["format"], "frac", k)
        nt = tries.get("no_template") or {}
        add("template_refused", int(nt.get("refused") or 0), "flag", "KGGF written without a chat template")

    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {len(rows)} score rows and figures in {FIG}")
    for p in sorted(FIG.glob("*.png")):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
