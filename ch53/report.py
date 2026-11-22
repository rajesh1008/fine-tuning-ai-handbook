"""Figures in figures/ch53/ and a list of scoreboard rows (merged later under flock)."""
import json
from pathlib import Path
from common import *
from kiln.plots import fig, save, PALETTE, HATCH, STYLES


def R():
    return results()


def val(key, *path, default=None):
    cur = R().get(key, {}).get("value")
    if cur is None:
        return default
    for p in path:
        if cur is None:
            return default
        cur = cur[p] if not isinstance(p, int) else (cur[p] if isinstance(cur, list) else cur)
    return cur if cur is not None else default


def zoo_rows():
    return val("zoo", "rows") or {}


def main():
    out_rows = []

    # 1. Tensor-level format error.
    tens = val("fp_tensors") or {}
    if tens:
        f, ax = fig(6, 4)
        names = [k for k in ("fp32", "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "mxfp4", "nvfp4") if k in tens]
        ax.bar(range(len(names)), [tens[k]["rmse"] for k in names], color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("Reconstruction RMSE")
        ax.set_xlabel("Storage format")
        save(f, 53, "fp_rmse")
        print("wrote figures/ch53/fp_rmse.png")

    # 2. Parameter bill.
    bill = val("fp_model", "bill") or {}
    if bill:
        f, ax = fig(6, 4)
        keys = [k for k in ("embed", "head", "linear", "norm", "other") if bill.get(k)]
        ax.bar(range(len(keys)), [bill[k] for k in keys], color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys)
        ax.set_ylabel("Parameters")
        ax.set_xlabel("Where the 14M parameters sit")
        save(f, 53, "param_bill")
        print("wrote figures/ch53/param_bill.png")

    # 3. Group-size sweep.
    sweep = val("int_group_sweep", "rows") or {}
    if sweep:
        f, ax = fig(6, 4)
        for bits, st, lab in ((8, STYLES[0], "INT8"), (4, STYLES[1], "INT4")):
            xs, ys = [], []
            for g in (16, 32, 64, 128, 256):
                row = sweep.get(f"w{bits}_g{g}")
                if row:
                    xs.append(g); ys.append(row["rmse"])
            ax.plot(xs, ys, label=lab, **st)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Group size (input channels)")
        ax.set_ylabel("Weight RMSE")
        ax.legend(frameon=False)
        save(f, 53, "group_size")
        print("wrote figures/ch53/group_size.png")

    # 4. Perplexity against bits per weight (the chapter's required plot).
    z = zoo_rows()
    if z:
        f, ax = fig(6, 4)
        # A readable subset, labelled.
        pick = ["fp32", "fp16", "bf16", "fp8_e4m3", "int8_channel", "int8_g64",
                "int4_g32", "int4_g64", "int4_g128", "nf4_dq", "q4_0",
                "gptq_int4_g128", "awq_int4_g128", "mxfp4", "nvfp4", "ternary_ptq"]
        pts = [(z[k]["bpw"], z[k]["ppl"], k) for k in pick if k in z]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], c=PALETTE[0], s=36, zorder=3)
        for bpw, ppl, k in pts:
            ax.annotate(k.replace("_", " "), (bpw, ppl), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color="0.2")
        ax.set_xlabel("Average bits per parameter (whole model)")
        ax.set_ylabel("Teacher-forced perplexity on 64 held-out notes")
        save(f, 53, "ppl_vs_bits")
        print("wrote figures/ch53/ppl_vs_bits.png")

        # 5. Scribe grades.
        f, ax = fig(6.2, 4.1)
        pick2 = [k for k in ["fp32", "fp16", "int8_g64", "int4_g64", "int4_tensor",
                             "nf4_dq", "q4_0", "gptq_int4_g128", "awq_int4_g128",
                             "mxfp4", "nvfp4", "ternary_ptq"] if k in z and "format" in z[k]]
        x = range(len(pick2))
        w = 0.38
        ax.bar([i - w/2 for i in x], [z[k]["format"] for k in pick2], width=w,
               label="Format", color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.bar([i + w/2 for i in x], [z[k]["all"] for k in pick2], width=w,
               label="All fields", color=PALETTE[1], hatch=HATCH[1], edgecolor="0.2")
        ax.set_xticks(list(x))
        ax.set_xticklabels([k.replace("_", "\n") for k in pick2], fontsize=7)
        ax.set_ylabel("Held-out fraction")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False)
        save(f, 53, "scribe_grades")
        print("wrote figures/ch53/scribe_grades.png")

        # 6. Logit gaps.
        f, ax = fig(6.2, 4.1)
        pick3 = [k for k in pick2 if k != "fp32"]
        ax.bar(range(len(pick3)), [z[k]["logit_max"] for k in pick3],
               color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.set_xticks(range(len(pick3)))
        ax.set_xticklabels([k.replace("_", "\n") for k in pick3], fontsize=7)
        ax.set_ylabel("Max abs logit gap versus fp32")
        save(f, 53, "logit_gap")
        print("wrote figures/ch53/logit_gap.png")

    # 7. GPTQ / AWQ layer RMSE.
    layer = val("gptq_awq_layer") or {}
    if layer:
        f, ax = fig(6, 4)
        labs = ["RTN, per-channel", "RTN, group 128", "GPTQ, group 128", "AWQ, group 128"]
        ys = [layer.get("rtn_rmse"), layer.get("rtn_g_rmse"), layer.get("gptq_rmse"), layer.get("awq_rmse")]
        ax.bar(range(4), ys, color=[PALETTE[i % 4] for i in range(4)],
               hatch=[HATCH[i % 5] for i in range(4)], edgecolor="0.2")
        ax.set_xticks(range(4))
        ax.set_xticklabels(labs, rotation=15, ha="right")
        ax.set_ylabel("Weight RMSE on one MLP up-projection")
        save(f, 53, "gptq_awq_layer")
        print("wrote figures/ch53/gptq_awq_layer.png")

    # 8. LLM.int8 mixed vs naive.
    out = val("int8_outliers", "layers") or {}
    if out:
        f, ax = fig(6.2, 4.1)
        names = list(out.keys())
        # Shorten layer names.
        def short(n):
            return n.replace("gpt_neox.layers.", "L").replace(".attention.", ".a.").replace(".mlp.", ".m.")
        x = range(len(names))
        w = 0.38
        ax.bar([i - w/2 for i in x], [out[k]["mixed_rmse"] for k in names], width=w,
               label="LLM.int8() mixed", color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.bar([i + w/2 for i in x], [out[k]["naive_rmse"] for k in names], width=w,
               label="Naive INT8", color=PALETTE[1], hatch=HATCH[1], edgecolor="0.2")
        ax.set_xticks(list(x))
        ax.set_xticklabels([short(k) for k in names], rotation=90, fontsize=6)
        ax.set_ylabel("Matmul RMSE versus fp32")
        ax.legend(frameon=False)
        save(f, 53, "int8_outliers")
        print("wrote figures/ch53/int8_outliers.png")

    # 9. BitNet curves.
    bh = val("bitnet") or {}
    if bh.get("fp32_hist"):
        f, ax = fig(6, 4)
        for hist, st, lab in ((bh["fp32_hist"], STYLES[0], "fp32 Wren"),
                              (bh["bit_hist"], STYLES[1], "BitLinear Wren")):
            ax.plot([h[0] for h in hist], [h[2] for h in hist], label=lab, **st)
        ax.axhline(bh.get("ptq_val", float("nan")), color=PALETTE[2], ls=":", label="fp32, then ternary PTQ")
        ax.set_xlabel("Step")
        ax.set_ylabel("Validation cross-entropy")
        ax.legend(frameon=False)
        save(f, 53, "bitnet_curves")
        print("wrote figures/ch53/bitnet_curves.png")

    # 10. FlexGen offload stacks for 70B.
    flex = val("flexgen") or {}
    if flex:
        f, ax = fig(6.2, 4.1)
        labels, gpu, cpu, disk = [], [], [], []
        for bits, machine in ((16, "80"), (8, "80"), (4, "80"), (16, "24"), (8, "24"), (4, "24")):
            key = f"70b_w{bits}" if machine == "80" else f"70b_w{bits}_24"
            row = flex.get(key)
            if not row:
                continue
            labels.append(f"W{bits}\n{machine} GiB")
            gpu.append(row["w_gpu"] / 1e9)
            cpu.append(row["w_cpu"] / 1e9)
            disk.append(row["w_disk"] / 1e9)
        x = range(len(labels))
        ax.bar(x, gpu, label="GPU weights", color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.bar(x, cpu, bottom=gpu, label="CPU weights", color=PALETTE[1], hatch=HATCH[1], edgecolor="0.2")
        ax.bar(x, disk, bottom=[a + b for a, b in zip(gpu, cpu)],
               label="Disk weights", color=PALETTE[2], hatch=HATCH[2], edgecolor="0.2")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("Weight placement (GB)")
        ax.legend(frameon=False)
        save(f, 53, "flex_offload")
        print("wrote figures/ch53/flex_offload.png")

    # 11. Injection.
    inj = val("inject") or {}
    if inj.get("ok"):
        f, ax = fig(6, 4)
        labs = ["fp32", "INT4 asy g64", "INT4 asy g64,\nzero-point flipped"]
        fmt = [inj.get("fp32_format", 0), inj["ok"].get("format", 0), inj["broken"].get("format", 0)]
        ppl = [inj.get("fp32_ppl", 0), inj["ok"].get("ppl", 0), inj["broken"].get("ppl", 0)]
        ax.bar([0, 1, 2], fmt, color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labs)
        ax.set_ylabel("Held-out format fraction")
        ax.set_ylim(0, 1.05)
        save(f, 53, "inject_format")
        print("wrote figures/ch53/inject_format.png")
        f, ax = fig(6, 4)
        ax.bar([0, 1, 2], ppl, color=PALETTE[1], hatch=HATCH[1], edgecolor="0.2")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labs)
        ax.set_ylabel("Teacher-forced perplexity")
        save(f, 53, "inject_ppl")
        print("wrote figures/ch53/inject_ppl.png")

    # 12. Try-its.
    tr = val("try_its") or {}
    if tr:
        f, ax = fig(6, 4)
        keys = list(tr.keys())
        ax.bar(range(len(keys)), [tr[k]["ppl"] for k in keys], color=PALETTE[0], hatch=HATCH[0], edgecolor="0.2")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k.replace("int4_", "").replace("_", "\n") for k in keys], fontsize=8)
        ax.set_ylabel("Teacher-forced perplexity")
        save(f, 53, "try_its")
        print("wrote figures/ch53/try_its.png")

    # Scoreboard rows (written to a sidecar; the chapter merge happens under flock).
    def add(metric, value, unit="", note=""):
        if value is None:
            return
        out_rows.append(dict(chapter=53, metric=metric, value=value, unit=unit, note=note))

    add("scribe_params", val("zoo", "params") or val("fp_model", "total"), "params",
        "Merged Chapter 24 Juno Scribe LoRA r=8 on Pythia-14M")
    if bill:
        add("params_embed", bill.get("embed"), "params", "Input embeddings")
        add("params_head", bill.get("head"), "params", "Output head")
        add("params_linear", bill.get("linear"), "params", "Body Linear weights")
        add("params_norm", bill.get("norm"), "params", "Norm scales and biases")
    z = zoo_rows()
    if z.get("fp32"):
        add("scribe_fp32_ppl", z["fp32"]["ppl"], "ppl", "Teacher-forced PPL on 64 held-out notes")
        add("scribe_fp32_format", z["fp32"]["format"], "fraction", "Shipped merged model, fp32 inference")
        add("scribe_fp32_all", z["fp32"]["all"], "fraction", "Shipped merged model, fp32 inference")
    for k, note in (
        ("int8_g64", "INT8 group-64, head left in fp32"),
        ("int4_g64", "INT4 group-64, head left in fp32"),
        ("int4_tensor", "INT4 per-tensor, head left in fp32"),
        ("gptq_int4_g128", "GPTQ INT4 group-128, head left in fp32"),
        ("awq_int4_g128", "AWQ INT4 group-128, head left in fp32"),
        ("nf4_dq", "NF4 with double quantisation, head left in fp32"),
        ("q4_0", "ggml Q4_0, head left in fp32"),
        ("mxfp4", "MXFP4, head left in fp32"),
        ("nvfp4", "NVFP4, head left in fp32"),
        ("ternary_ptq", "Absmean ternary PTQ, head left in fp32"),
    ):
        if k in z:
            add(f"{k}_ppl", z[k]["ppl"], "ppl", note)
            add(f"{k}_format", z[k].get("format"), "fraction", note)
            add(f"{k}_all", z[k].get("all"), "fraction", note)
            add(f"{k}_bpw", z[k]["bpw"], "bits", "Whole-model average including unquantised leftovers")
            add(f"{k}_logit_max", z[k]["logit_max"], "logit", note)
    if inj.get("broken"):
        add("inject_ppl", inj["broken"]["ppl"], "ppl", "Asymmetric INT4 group-64 with flipped zero-point")
        add("inject_format", inj["broken"].get("format"), "fraction", "Flipped zero-point")
        add("inject_all", inj["broken"].get("all"), "fraction", "Flipped zero-point")
        add("inject_weight_rmse", inj["broken"].get("weight_rmse"), "rmse", "Flipped zero-point")
        add("ok_asy_ppl", inj["ok"]["ppl"], "ppl", "Correct asymmetric INT4 group-64")
        add("ok_asy_format", inj["ok"].get("format"), "fraction", "Correct asymmetric INT4 group-64")
    if bh:
        add("bitnet_fp32_val", bh.get("fp32_val"), "nll", "Tiny Wren, fp32")
        add("bitnet_native_val", bh.get("bit_val"), "nll", "Tiny Wren, BitLinear trained")
        add("bitnet_ptq_val", bh.get("ptq_val"), "nll", "Tiny Wren, fp32 then absmean snap")
        add("bitnet_zero_frac", bh.get("zero_frac"), "fraction", "Fraction of ternary weights that landed on 0")
    ol = val("int8_outliers") or {}
    if ol:
        add("int8_outlier_frac", ol.get("mean_frac"), "fraction", "Mean fraction of outlier features at threshold 6.0")
        add("int8_mixed_rmse", ol.get("mean_mixed"), "rmse", "LLM.int8()-style mixed matmul")
        add("int8_naive_rmse", ol.get("mean_naive"), "rmse", "Naive INT8 matmul including outliers")
    if flex.get("timing"):
        add("offload_disk_s", flex["timing"]["disk_s"], "s", "Layer-by-layer memmap load of the 14M weights")
        add("offload_ram_s", flex["timing"]["ram_s"], "s", "In-RAM walk of the same tensors")
        add("offload_ratio", flex["timing"]["ratio"], "ratio", "Disk-backed load over in-RAM walk")
    if flex.get("70b_w4_24"):
        add("envelope_70b_w4_disk_gb", flex["70b_w4_24"]["w_disk"] / 1e9, "GB",
            "70B W4, seq 2048, 24 GiB GPU + 64 GiB CPU, leftover weights on disk")
    if flex.get("70b_w4"):
        add("envelope_70b_w4_80_disk_gb", flex["70b_w4"]["w_disk"] / 1e9, "GB",
            "70B W4, seq 2048, 80 GiB GPU + 256 GiB CPU")

    path = ROOT / "ch53" / "score_rows.json"
    path.write_text(json.dumps(out_rows, indent=1))
    print(f"wrote {path}  ({len(out_rows)} rows)")
    print("report done")


if __name__ == "__main__":
    main()
