"""Figures and scoreboard rows for Chapter 56."""
import json
import common as C
from kiln.plots import fig, save, PALETTE
from kiln import ROOT

OUT = ROOT / "ch56" / "score_rows.json"


def row(metric, value, unit, note):
    return {"chapter": 56, "metric": metric, "value": value, "unit": unit, "note": note}


def val(R, key):
    block = R.get(key) or {}
    return block.get("value")


def add(rows, metric, value, unit, note):
    if value is None:
        return
    rows.append(row(metric, value, unit, note))


def main():
    R = C.results()
    rows = []

    prof = val(R, "profile-all") or {}
    by = prof.get("by_op") or {}
    if by:
        items = sorted(by.items(), key=lambda kv: -kv[1])[:10]
        f, ax = fig(6.4, 4.0)
        labels = [k for k, _ in items][::-1]
        us = [v / 1000.0 for _, v in items][::-1]
        ax.barh(labels, us, color=PALETTE[0], edgecolor="#14283c")
        ax.set_xlabel("Total recorded operator time (ms)")
        ax.set_title("ONNX Runtime CPU profile, graph-opt ALL, seq 64")
        save(f, 56, "op_breakdown")

    dis = (val(R, "profile-disable") or {}).get("by_op") or {}
    if by and dis:
        keys = [k for k, _ in sorted(by.items(), key=lambda kv: -kv[1])[:8]]
        f, ax = fig(6.6, 4.0)
        x = range(len(keys))
        ax.bar([i - 0.2 for i in x], [dis.get(k, 0) / 1000.0 for k in keys], width=0.4, color=PALETTE[1], label="DISABLE")
        ax.bar([i + 0.2 for i in x], [by.get(k, 0) / 1000.0 for k in keys], width=0.4, color=PALETTE[2], label="ALL")
        ax.set_xticks(list(x))
        ax.set_xticklabels(keys, rotation=25, ha="right")
        ax.set_ylabel("Total recorded operator time (ms)")
        ax.set_title("Same 20 warm runs, two optimisation levels")
        ax.legend(fontsize=8)
        save(f, 56, "opt_profile_compare")

    opt = val(R, "opt-levels") or {}
    orows = opt.get("rows") or []
    if orows:
        f, ax = fig(6.2, 3.8)
        labs = [r["level"] for r in orows]
        ax.bar(labs, [r["mean_s"] * 1000 for r in orows], color=PALETTE[0], edgecolor="#14283c")
        ax.set_ylabel("Mean prefill time (ms), seq 64")
        ax.set_title("Graph optimisation level, CPUExecutionProvider")
        save(f, 56, "opt_latency")
        f, ax = fig(6.2, 3.8)
        ax.bar(labs, [r["nodes"] for r in orows], color=PALETTE[2], edgecolor="#14283c")
        ax.set_ylabel("Nodes in the serialised graph")
        ax.set_title("Node count after each optimisation level")
        save(f, 56, "opt_nodes")

    lat = val(R, "latency-vs-seq") or []
    if lat:
        f, ax = fig(6.2, 3.8)
        ax.plot([r["seq"] for r in lat], [r.get("mean_s", r.get("mean")) * 1000 for r in lat], color=PALETTE[0], marker="o")
        ax.set_xlabel("Input sequence length")
        ax.set_ylabel("Mean prefill time (ms)")
        ax.set_title("ONNX Runtime ALL, batch 1, CPU")
        save(f, 56, "latency_vs_seq")

    io = val(R, "io-binding") or {}
    if io.get("copy") and io.get("io_bind"):
        f, ax = fig(5.6, 3.6)
        ax.bar(["Copy I/O", "I/O binding"],
               [io["copy"]["mean"] * 1000, io["io_bind"]["mean"] * 1000],
               color=[PALETTE[0], PALETTE[1]], edgecolor="#14283c")
        ax.set_ylabel("Mean prefill time (ms), seq 64")
        ax.set_title("I/O binding on this CPU box")
        save(f, 56, "io_binding")

    insp = val(R, "inspect-fp32") or {}
    q = val(R, "quant-int8") or {}
    u = val(R, "try-uint8-default") or {}
    sizes = [(n, b) for n, b in (("fp32 ONNX", insp.get("bytes")),
                                 ("INT8 MatMul/Gemm", q.get("bytes")),
                                 ("QUInt8 default", u.get("bytes"))) if b]
    if sizes:
        f, ax = fig(6.0, 3.6)
        ax.bar([n for n, _ in sizes], [b / 1e6 for _, b in sizes], color=PALETTE[0], edgecolor="#14283c")
        ax.set_ylabel("File size (MB)")
        ax.set_title("Exported Scribe graphs on disk")
        save(f, 56, "file_sizes")

    def grade(key):
        return val(R, key) or {}

    gkeys = [
        ("PyTorch fp32", "grade-pt"),
        ("ORT ALL", "grade-ort-all"),
        ("ORT DISABLE", "grade-ort-disable"),
        ("ORT INT8", "grade-int8"),
        ("BERT optimiser", "try-bert-optimizer"),
        ("QUInt8 default", "try-uint8-default"),
        ("Inverted mask", "inject-delta"),
    ]
    formats, ppls, labs = [], [], []
    for lab, k in gkeys:
        v = (grade(k).get("broken") or {}) if k == "inject-delta" else grade(k)
        if not v:
            continue
        labs.append(lab)
        formats.append(v.get("format") if v.get("format") is not None else 0)
        ppls.append(v.get("ppl") or 0)
    if labs:
        f, ax = fig(7.2, 4.0)
        ax.bar(labs, formats, color=PALETTE[2], edgecolor="#14283c")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("SOAP format")
        ax.set_title("Held-out format across runtimes")
        ax.tick_params(axis="x", rotation=20)
        save(f, 56, "runtime_format")
        f, ax = fig(7.2, 4.0)
        ax.bar(labs, ppls, color=PALETTE[0], edgecolor="#14283c")
        ax.set_ylabel("Teacher-forced perplexity")
        ax.set_title("Held-out perplexity across runtimes")
        ax.tick_params(axis="x", rotation=20)
        pos = [p for p in ppls if p > 0]
        if pos and max(ppls) > 20 * max(min(pos), 1e-9):
            ax.set_yscale("log")
        save(f, 56, "runtime_ppl")

    inj = grade("inject-delta")
    if inj.get("honest") and inj.get("broken"):
        f, ax = fig(5.6, 3.6)
        ax.bar(["Honest mask", "Inverted mask"],
               [inj["honest"]["format"], inj["broken"]["format"]],
               color=[PALETTE[2], PALETTE[3]], edgecolor="#14283c")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("SOAP format")
        ax.set_title("Same ONNX file, inverted attention mask")
        save(f, 56, "inject_format")
        f, ax = fig(5.6, 3.6)
        ax.bar(["Honest mask", "Inverted mask"],
               [inj["honest"]["ppl"], inj["broken"]["ppl"]],
               color=[PALETTE[0], PALETTE[1]], edgecolor="#14283c")
        ax.set_ylabel("Teacher-forced perplexity")
        ax.set_title("The inverted mask also moves perplexity")
        if inj["broken"]["ppl"] > 20 * max(inj["honest"]["ppl"], 1e-9):
            ax.set_yscale("log")
        save(f, 56, "inject_ppl")

    pt, oa, od, qi = grade("grade-pt"), grade("grade-ort-all"), grade("grade-ort-disable"), grade("grade-int8")
    par = grade("parity-pt-ort")
    add(rows, "pt_format", pt.get("format"), "frac", "SOAP format of the PyTorch merged Scribe")
    add(rows, "pt_all_fields", pt.get("all"), "frac", "All-fields of the PyTorch merged Scribe")
    add(rows, "pt_ppl", pt.get("ppl"), "ppl", "Teacher-forced PPL of the PyTorch merged Scribe")
    add(rows, "ort_all_format", oa.get("format"), "frac", "SOAP format, ONNX Runtime graph-opt ALL")
    add(rows, "ort_all_all_fields", oa.get("all"), "frac", "All-fields, ONNX Runtime graph-opt ALL")
    add(rows, "ort_all_ppl", oa.get("ppl"), "ppl", "Teacher-forced PPL, ONNX Runtime graph-opt ALL")
    add(rows, "ort_disable_format", od.get("format"), "frac", "SOAP format, ONNX Runtime graph-opt DISABLE")
    add(rows, "ort_disable_ppl", od.get("ppl"), "ppl", "Teacher-forced PPL, ONNX Runtime graph-opt DISABLE")
    add(rows, "int8_format", qi.get("format"), "frac", "SOAP format, ORT dynamic INT8 on MatMul/Gemm")
    add(rows, "int8_all_fields", qi.get("all"), "frac", "All-fields, ORT dynamic INT8 on MatMul/Gemm")
    add(rows, "int8_ppl", qi.get("ppl"), "ppl", "Teacher-forced PPL, ORT dynamic INT8 on MatMul/Gemm")
    add(rows, "parity_logit_max", par.get("logit_max"), "logit", "Max abs logit gap, PyTorch vs ORT ALL, probe note")
    add(rows, "parity_argmax", par.get("argmax"), "frac", "Argmax agreement, PyTorch vs ORT ALL, probe note")
    add(rows, "fp32_onnx_bytes", insp.get("bytes"), "bytes", "Exported fp32 ONNX file size")
    add(rows, "fp32_onnx_nodes", insp.get("nodes"), "nodes", "Nodes in the exported fp32 ONNX graph")
    add(rows, "int8_onnx_bytes", q.get("bytes"), "bytes", "Dynamic INT8 ONNX file size, MatMul/Gemm QInt8")
    if orows:
        for r in orows:
            add(rows, f"opt_{r['level'].lower()}_mean_s", r["mean_s"], "s",
                f"Mean prefill seconds, seq 64, graph-opt {r['level']}")
            add(rows, f"opt_{r['level'].lower()}_nodes", r["nodes"], "nodes",
                f"Serialised node count, graph-opt {r['level']}")
    if io.get("copy"):
        add(rows, "copy_io_mean_s", io["copy"]["mean"], "s", "Mean prefill seconds with copy I/O, seq 64")
        add(rows, "iobind_mean_s", io["io_bind"]["mean"], "s", "Mean prefill seconds with I/O binding, seq 64")
    if inj.get("honest"):
        add(rows, "inject_honest_format", inj["honest"]["format"], "frac", "Format, honest attention mask")
        add(rows, "inject_honest_ppl", inj["honest"]["ppl"], "ppl", "PPL, honest attention mask")
        add(rows, "inject_broken_format", inj["broken"]["format"], "frac", "Format, inverted attention mask, same ONNX file")
        add(rows, "inject_broken_ppl", inj["broken"]["ppl"], "ppl", "PPL, inverted attention mask, same ONNX file")
        add(rows, "inject_bytes", inj.get("bytes"), "bytes", "Byte count of the shared fp32 ONNX file")
    cuda = grade("try-cuda-fallback")
    if cuda:
        actual = cuda.get("actual") or []
        add(rows, "cuda_fallback_is_cpu", int(actual == ["CPUExecutionProvider"]), "bool",
            "1 if a CUDA+CPU request ran on CPUExecutionProvider only")
    if u:
        add(rows, "uint8_default_format", u.get("format"), "frac", "Format, default QUInt8 dynamic quantisation")
        add(rows, "uint8_default_ppl", u.get("ppl"), "ppl", "PPL, default QUInt8 dynamic quantisation")
        add(rows, "uint8_default_bytes", u.get("bytes"), "bytes", "File size, default QUInt8 dynamic quantisation")
    bert = grade("try-bert-optimizer")
    if bert:
        add(rows, "bert_opt_format", bert.get("format"), "frac", "Format, onnxruntime.transformers optimizer with model_type=bert")
        add(rows, "bert_opt_ppl", bert.get("ppl"), "ppl", "PPL, transformer optimiser with model_type=bert")
        add(rows, "bert_opt_nodes", bert.get("nodes"), "nodes", "Node count after transformer optimiser with model_type=bert")
    if by:
        add(rows, "profile_all_total_us", prof.get("total_us"), "us", "Sum of Node durations, ORT profile ALL, seq 64")

    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {len(rows)} score rows and figures in {ROOT / 'figures' / 'ch56'}")
    for p in sorted((ROOT / "figures" / "ch56").glob("*.png")):
        print(f"wrote figures/ch56/{p.name}")


if __name__ == "__main__":
    main()
