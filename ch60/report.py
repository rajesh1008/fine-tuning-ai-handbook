"""Write OUTPUT.txt, scoreboard rows, and figures for Chapter 60."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch60.common import *
from kiln.plots import fig, save, PALETTE, HATCH

FIGDIR = ROOT / "figures" / "ch60"
FIGDIR.mkdir(parents=True, exist_ok=True)


def val(key):
    return results()[key]["value"]


def main():
    out = []
    def P(s=""):
        print(s)
        out.append(s)

    fw = val("frameworks")
    pt = val("pytorch-kv-16")
    of = val("ort-fp32-16")
    oi = val("ort-int8-16")
    mf = val("modelfile-honest-16")
    mem = val("memory-envelope")
    rw = val("resident-vs-reload")
    hon = val("inject-honest-modelfile")
    inj = val("inject-notemplate")
    res, rel = rw["resident"], rw["reload"]

    P("== frameworks ==")
    im = fw["imports"]
    P(f"llama_cpp {im['llama_cpp']['ok']} ollama {im['ollama']['ok']} mlx {im['mlx']['ok']} "
      f"mlx_lm {im['mlx_lm']['ok']} executorch {im['executorch']['ok']} "
      f"onnxruntime {im['onnxruntime']['ok']} onnxruntime_version {im['onnxruntime'].get('version')} "
      f"onnxruntime_genai {im['onnxruntime_genai']['ok']} lmstudio {im['lmstudio']['ok']} "
      f"torch {fw['torch']} cuda {fw['cuda']} "
      f"which_ollama {fw['bins']['ollama']} which_llama_cli {fw['bins']['llama-cli']} "
      f"which_adb {fw['bins']['adb']} rapl {fw['rapl']['ok']} "
      f"machine {fw['mlx']['machine']} system {fw['platform']['system']} "
      f"nproc {fw['platform']['nproc']} affinity {fw['platform']['sched_affinity']} "
      f"threads {fw['threads']}")
    P("== pytorch-kv-16 ==")
    P(f"format {pt['format']} all {pt['all']} stopped {pt['stopped']} mean_new {pt['mean_new']} "
      f"wall_s {pt['wall_s']} tokens_per_s {pt['tokens_per_s']} mean_ttft_s {pt['mean_ttft_s']} "
      f"cpu_s {pt['cpu_s']} rss_bytes {pt['rss_bytes']} weight_bytes {pt['weight_bytes']} "
      f"J_at_15W {pt['energy']['J_at_15W']} J_at_45W {pt['energy']['J_at_45W']} n {pt['n']}")
    P("== ort-fp32-16 ==")
    P(f"format {of['format']} all {of['all']} stopped {of['stopped']} mean_new {of['mean_new']} "
      f"wall_s {of['wall_s']} tokens_per_s {of['tokens_per_s']} mean_ttft_s {of['mean_ttft_s']} "
      f"cpu_s {of['cpu_s']} rss_bytes {of['rss_bytes']} weight_bytes {of['weight_bytes']} "
      f"J_at_15W {of['energy']['J_at_15W']} J_at_45W {of['energy']['J_at_45W']} "
      f"providers {of['providers']}")
    P("== ort-int8-16 ==")
    P(f"format {oi['format']} all {oi['all']} stopped {oi['stopped']} mean_new {oi['mean_new']} "
      f"wall_s {oi['wall_s']} tokens_per_s {oi['tokens_per_s']} mean_ttft_s {oi['mean_ttft_s']} "
      f"cpu_s {oi['cpu_s']} rss_bytes {oi['rss_bytes']} weight_bytes {oi['weight_bytes']} "
      f"J_at_15W {oi['energy']['J_at_15W']} J_at_45W {oi['energy']['J_at_45W']} "
      f"providers {oi['providers']}")
    P("== modelfile-honest-16 ==")
    P(f"format {mf['format']} all {mf['all']} stopped {mf['stopped']} mean_new {mf['mean_new']} "
      f"wall_s {mf['wall_s']} tokens_per_s {mf['tokens_per_s']} mean_ttft_s {mf['mean_ttft_s']} "
      f"cpu_s {mf['cpu_s']} template {mf['template']}")
    P("== memory-envelope ==")
    P(f"weight_fp32 {mem['weight_fp32']} onnx_fp32 {mem['onnx_fp32']} onnx_int8 {mem['onnx_int8']} "
      f"params {mem['params']} kv_bytes_per_token_fp32 {mem['kv_bytes_per_token_fp32']}")
    for r in mem["rows"]:
        P(f"ctx {r['ctx']} kv_bytes_fp32 {r['kv_bytes_fp32']} base_plus_kv_fp32 {r['base_plus_kv_fp32']}")
    P("== resident-vs-reload ==")
    P(f"resident_n {res['n']} resident_wall_s {res['wall_s']} resident_cpu_s {res['cpu_s']} "
      f"resident_rss {res['rss_bytes']} resident_format {res['grade']['format']} "
      f"resident_all {res['grade']['all']}")
    P(f"reload_generate_wall_s {rel['wall_s']} load_plus_generate_wall_s {rel['load_plus_generate_wall_s']} "
      f"mean_load_plus_generate_s {rel['mean_load_plus_generate_s']} "
      f"reload_format {rel['grade_load']['format']} reload_all {rel['grade_load'].get('all', rel['grade']['all'])}")
    P("== inject-honest-modelfile ==")
    P(f"format {hon['format']} all {hon['all']} stopped {hon['stopped']} wall_s {hon['wall_s']} "
      f"tokens_per_s {hon['tokens_per_s']} cpu_s {hon['cpu_s']} rss_bytes {hon['rss_bytes']} "
      f"J_at_15W {hon['energy']['J_at_15W']} template {hon['template']} "
      f"weight_bytes {hon['weight_bytes']}")
    P("== inject-notemplate ==")
    P(f"format {inj['format']} all {inj['all']} stopped {inj['stopped']} wall_s {inj['wall_s']} "
      f"tokens_per_s {inj['tokens_per_s']} cpu_s {inj['cpu_s']} rss_bytes {inj['rss_bytes']} "
      f"J_at_15W {inj['energy']['J_at_15W']} template {inj['template']} "
      f"weight_bytes {inj['weight_bytes']}")

    labs = ["PyTorch + KV", "ORT fp32", "ORT int8"]
    tps = [pt["tokens_per_s"], of["tokens_per_s"], oi["tokens_per_s"]]
    walls = [pt["wall_s"], of["wall_s"], oi["wall_s"]]
    ttfts = [pt["mean_ttft_s"]*1e3, of["mean_ttft_s"]*1e3, oi["mean_ttft_s"]*1e3]
    js = [pt["energy"]["J_at_15W"], of["energy"]["J_at_15W"], oi["energy"]["J_at_15W"]]
    js45 = [pt["energy"]["J_at_45W"], of["energy"]["J_at_45W"], oi["energy"]["J_at_45W"]]
    fmts = [pt["format"], of["format"], oi["format"]]
    alls = [pt["all"], of["all"], oi["all"]]
    x = np.arange(3)

    # 1. required: tokens/s by runtime on this CPU (the "device" plot we can defend)
    f, ax = fig(6.4, 3.6)
    ax.bar(x, tps, color=[PALETTE[0], PALETTE[2], PALETTE[1]], hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Output tokens / s (this CPU)")
    save(f, 60, "tokens_per_s")

    # 2. wall
    f, ax = fig(6.4, 3.6)
    ax.bar(x, walls, color=[PALETTE[0], PALETTE[2], PALETTE[1]], hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks(x, labs)
    ax.set_ylabel("16-note wall time (s, CPU)")
    save(f, 60, "wall_16")

    # 3. TTFT
    f, ax = fig(6.4, 3.6)
    ax.bar(x, ttfts, color=[PALETTE[0], PALETTE[2], PALETTE[1]], hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Mean TTFT (ms, CPU)")
    save(f, 60, "ttft")

    # 4. energy envelope at 15W
    f, ax = fig(6.4, 3.6)
    ax.bar(x, js, color=[PALETTE[0], PALETTE[2], PALETTE[1]], hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Energy envelope at 15 W (J)")
    save(f, 60, "energy_15W")

    # 5. 15W vs 45W envelopes
    f, ax = fig(6.4, 3.6)
    w = 0.35
    ax.bar(x - w/2, js, w, label="15 W envelope", color=PALETTE[2], hatch=HATCH[2])
    ax.bar(x + w/2, js45, w, label="45 W envelope", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Energy envelope (J)")
    ax.legend()
    save(f, 60, "energy_15_45")

    # 6. quality
    f, ax = fig(6.4, 3.6)
    w = 0.35
    ax.bar(x - w/2, fmts, w, label="Format", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, alls, w, label="All-fields", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labs)
    ax.set_ylabel("SOAP score (16 notes)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 60, "quality_runtimes")

    # 7. file sizes
    f, ax = fig(6.2, 3.6)
    sizes = [mem["weight_fp32"]/1e6, mem["onnx_fp32"]/1e6, mem["onnx_int8"]/1e6]
    ax.bar([0, 1, 2], sizes, color=[PALETTE[0], PALETTE[2], PALETTE[1]],
           hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks([0, 1, 2], ["PyTorch fp32\nweights", "ONNX fp32\nfile", "ONNX int8\nfile"])
    ax.set_ylabel("Megabytes")
    save(f, 60, "file_sizes")

    # 8. memory envelope vs context
    f, ax = fig(6.4, 3.6)
    ctxs = [r["ctx"] for r in mem["rows"]]
    ax.plot(ctxs, [r["base_plus_kv_fp32"]/1e6 for r in mem["rows"]],
            color=PALETTE[0], ls="-", marker="o", label="fp32 weights + KV")
    ax.plot(ctxs, [r["kv_bytes_fp32"]/1e6 for r in mem["rows"]],
            color=PALETTE[1], ls="--", marker="s", label="KV only")
    ax.set_xlabel("Context length (tokens)")
    ax.set_ylabel("Megabytes (envelope)")
    ax.legend()
    save(f, 60, "memory_vs_ctx")

    # 9. resident vs reload (4 notes)
    f, ax = fig(6.4, 3.6)
    ax.bar([0, 1], [res["wall_s"], rel["load_plus_generate_wall_s"]],
           color=[PALETTE[2], PALETTE[1]], hatch=[HATCH[2], HATCH[1]])
    ax.set_xticks([0, 1], ["Resident model\n(4 notes)", "Reload weights\neach note"])
    ax.set_ylabel("Wall time (s, CPU)")
    save(f, 60, "resident_vs_reload")

    # 10. inject format
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["format"], inj["format"]], color=[PALETTE[0], PALETTE[3]],
           hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Modelfile with\nTEMPLATE kiln", "Modelfile omits\nTEMPLATE"])
    ax.set_ylabel("SOAP format (16 notes)")
    ax.set_ylim(0, 1.05)
    save(f, 60, "inject_format")

    # 11. inject wall (faster when broken)
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["wall_s"], inj["wall_s"]], color=[PALETTE[0], PALETTE[3]],
           hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Modelfile with\nTEMPLATE kiln", "Modelfile omits\nTEMPLATE"])
    ax.set_ylabel("16-note wall time (s, CPU)")
    save(f, 60, "inject_wall")

    # 12. inject tokens/s
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["tokens_per_s"], inj["tokens_per_s"]], color=[PALETTE[0], PALETTE[3]],
           hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Modelfile with\nTEMPLATE kiln", "Modelfile omits\nTEMPLATE"])
    ax.set_ylabel("Output tokens / s (this CPU)")
    save(f, 60, "inject_tokens")

    rows = [
        {"chapter": 60, "metric": "ollama_installed", "value": int(im["ollama"]["ok"]), "unit": "bool",
         "note": "Ollama import and binary on this box"},
        {"chapter": 60, "metric": "mlx_installed", "value": int(im["mlx"]["ok"]), "unit": "bool",
         "note": "MLX import on this box"},
        {"chapter": 60, "metric": "executorch_installed", "value": int(im["executorch"]["ok"]), "unit": "bool",
         "note": "ExecuTorch import on this box"},
        {"chapter": 60, "metric": "llama_cpp_installed", "value": int(im["llama_cpp"]["ok"]), "unit": "bool",
         "note": "llama_cpp import in code/.venv"},
        {"chapter": 60, "metric": "rapl", "value": int(fw["rapl"]["ok"]), "unit": "bool",
         "note": "intel-rapl present under /sys/class/powercap"},
        {"chapter": 60, "metric": "cuda", "value": int(fw["cuda"]), "unit": "bool",
         "note": "torch.cuda.is_available"},
        {"chapter": 60, "metric": "pt_format", "value": pt["format"], "unit": "frac",
         "note": "SOAP format, PyTorch paged KV, 16 notes, CPU"},
        {"chapter": 60, "metric": "pt_all", "value": pt["all"], "unit": "frac",
         "note": "All-fields, PyTorch paged KV, 16 notes; not a new official floor"},
        {"chapter": 60, "metric": "pt_tokens_per_s", "value": pt["tokens_per_s"], "unit": "tok/s",
         "note": "Output tokens/s, PyTorch paged KV, 16 notes, CPU"},
        {"chapter": 60, "metric": "pt_wall_s", "value": pt["wall_s"], "unit": "s",
         "note": "16-note wall, PyTorch paged KV, CPU"},
        {"chapter": 60, "metric": "pt_ttft_s", "value": pt["mean_ttft_s"], "unit": "s",
         "note": "Mean TTFT, PyTorch paged KV, CPU"},
        {"chapter": 60, "metric": "pt_cpu_s", "value": pt["cpu_s"], "unit": "s",
         "note": "CPU seconds, PyTorch paged KV, 16 notes"},
        {"chapter": 60, "metric": "pt_J_at_15W", "value": pt["energy"]["J_at_15W"], "unit": "J",
         "note": "Energy envelope: CPU seconds times 15 W, not RAPL"},
        {"chapter": 60, "metric": "ort_fp32_format", "value": of["format"], "unit": "frac",
         "note": "SOAP format, ORT fp32, 16 notes, no KV cache"},
        {"chapter": 60, "metric": "ort_fp32_all", "value": of["all"], "unit": "frac",
         "note": "All-fields, ORT fp32, 16 notes"},
        {"chapter": 60, "metric": "ort_fp32_tokens_per_s", "value": of["tokens_per_s"], "unit": "tok/s",
         "note": "Output tokens/s, ORT fp32 full-sequence logits, CPU"},
        {"chapter": 60, "metric": "ort_fp32_wall_s", "value": of["wall_s"], "unit": "s",
         "note": "16-note wall, ORT fp32, CPU"},
        {"chapter": 60, "metric": "ort_fp32_J_at_15W", "value": of["energy"]["J_at_15W"], "unit": "J",
         "note": "Energy envelope at 15 W, ORT fp32, not RAPL"},
        {"chapter": 60, "metric": "ort_int8_format", "value": oi["format"], "unit": "frac",
         "note": "SOAP format, ORT int8, 16 notes; 64-note card is separate"},
        {"chapter": 60, "metric": "ort_int8_all", "value": oi["all"], "unit": "frac",
         "note": "All-fields, ORT int8, 16 notes"},
        {"chapter": 60, "metric": "ort_int8_tokens_per_s", "value": oi["tokens_per_s"], "unit": "tok/s",
         "note": "Output tokens/s, ORT int8, CPU"},
        {"chapter": 60, "metric": "ort_int8_bytes", "value": oi["weight_bytes"], "unit": "bytes",
         "note": "scribe_int8.onnx file size"},
        {"chapter": 60, "metric": "kv_bytes_per_token", "value": mem["kv_bytes_per_token_fp32"], "unit": "bytes",
         "note": "fp32 K and V, 6 layers, 4 heads, head dim 32"},
        {"chapter": 60, "metric": "env_ctx512_bytes", "value": mem["rows"][1]["base_plus_kv_fp32"], "unit": "bytes",
         "note": "fp32 weights plus 512-token KV envelope"},
        {"chapter": 60, "metric": "resident_4_wall_s", "value": res["wall_s"], "unit": "s",
         "note": "4-note wall, resident merged Scribe, CPU"},
        {"chapter": 60, "metric": "reload_4_wall_s", "value": rel["load_plus_generate_wall_s"], "unit": "s",
         "note": "4-note wall including a weight reload per note, CPU"},
        {"chapter": 60, "metric": "inject_honest_format", "value": hon["format"], "unit": "frac",
         "note": "SOAP format, teaching Modelfile with TEMPLATE kiln"},
        {"chapter": 60, "metric": "inject_honest_all", "value": hon["all"], "unit": "frac",
         "note": "All-fields, teaching Modelfile with TEMPLATE kiln, 16 notes"},
        {"chapter": 60, "metric": "inject_notemplate_format", "value": inj["format"], "unit": "frac",
         "note": "SOAP format when the Modelfile omits TEMPLATE"},
        {"chapter": 60, "metric": "inject_notemplate_all", "value": inj["all"], "unit": "frac",
         "note": "All-fields when the Modelfile omits TEMPLATE"},
        {"chapter": 60, "metric": "inject_honest_wall_s", "value": hon["wall_s"], "unit": "s",
         "note": "16-note wall, honest Modelfile, CPU"},
        {"chapter": 60, "metric": "inject_notemplate_wall_s", "value": inj["wall_s"], "unit": "s",
         "note": "16-note wall, Modelfile omits TEMPLATE, CPU"},
        {"chapter": 60, "metric": "inject_weight_bytes", "value": hon["weight_bytes"], "unit": "bytes",
         "note": "Same fp32 weight envelope for honest and no-template runs"},
    ]
    (ROOT / "ch60" / "score_rows.json").write_text(json.dumps(rows, indent=1) + "\n")

    fig_info = []
    for p in sorted(FIGDIR.glob("*.png")):
        im = Image.open(p)
        a = im.size[0] / im.size[1]
        fig_info.append((p.name, im.size[0], im.size[1], a))
        P(f"== fig {p.name} {im.size[0]}x{im.size[1]} aspect {a:.3f}")
    P(f"== report rows {len(rows)} figures {len(fig_info)}")
    (ROOT / "ch60" / "OUTPUT.txt").write_text("\n".join(out) + "\n")
    print(f"REPORT_OK {len(rows)}")


if __name__ == "__main__":
    main()
