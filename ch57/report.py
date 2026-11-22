"""Write OUTPUT.txt, scoreboard rows, and figures for Chapter 57."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch57.common import *
from kiln.plots import fig, save, PALETTE, HATCH

FIGDIR = ROOT / "figures" / "ch57"
FIGDIR.mkdir(parents=True, exist_ok=True)


def rget(*keys):
    r = results()
    cur = r
    for k in keys:
        cur = cur[k] if isinstance(cur, dict) and k in cur else cur["value"][k]
    return cur


def val(key):
    return results()[key]["value"]


def main():
    out = []
    def P(s=""):
        print(s)
        out.append(s)

    pt, kv, kv16, nokv = val("grade-pt"), val("grade-kv"), val("grade-kv-16"), val("grade-nokv-16")
    sweep = val("latency-vs-batch")
    foot = val("kv-footprint")
    st_s, ct_s = val("sched-static-stagger"), val("sched-cont-stagger")
    st_b, ct_b = val("sched-static-burst"), val("sched-cont-burst")
    hon, swp = val("inject-honest"), val("inject-swap")
    api, mm, cost = val("try-api"), val("try-multimodel"), val("try-cost")

    P("== grade-pt ==")
    P(f"format {pt['format']} all {pt['all']} stopped {pt['stopped']} mean_new {pt['mean_new']}")
    P("== grade-kv ==")
    P(f"format {kv['format']} all {kv['all']} stopped {kv['stopped']} mean_new {kv['mean_new']} "
      f"total_s {kv['total_s']:.4f} mean_ttft_s {kv['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {kv['mean_prefill_ms']:.4f} mean_decode_ms {kv['mean_decode_ms']:.4f} n {kv['n']}")
    P("== grade-kv-16 ==")
    P(f"format {kv16['format']} all {kv16['all']} stopped {kv16['stopped']} mean_new {kv16['mean_new']} "
      f"total_s {kv16['total_s']:.4f} mean_ttft_s {kv16['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {kv16['mean_prefill_ms']:.4f} mean_decode_ms {kv16['mean_decode_ms']:.4f}")
    P("== grade-nokv-16 ==")
    P(f"format {nokv['format']} all {nokv['all']} stopped {nokv['stopped']} mean_new {nokv['mean_new']} "
      f"total_s {nokv['total_s']:.4f} mean_ttft_s {nokv['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {nokv['mean_prefill_ms']:.4f} mean_decode_ms {nokv['mean_decode_ms']:.4f}")
    P("== kv-vs-nokv-16-speedup ==")
    P(f"{nokv['total_s']/kv16['total_s']:.3f}")
    P("== latency-vs-batch ==")
    for row in sweep:
        P(f"batch {row['batch']} makespan_s {row['makespan_s']:.4f} mean_latency_s {row['mean_latency_s']:.4f} "
          f"mean_ttft_s {row['mean_ttft_s']:.4f} notes_per_s {row['notes_per_s']:.4f} "
          f"tokens_per_s {row['tokens_per_s']:.4f} mean_new {row['mean_new']:.2f}")
    P("== kv-footprint ==")
    P(f"kv_bytes_per_token {foot['kv_bytes_per_token']} block_bytes {foot['block_bytes']} "
      f"block_size {foot['block_size']}")
    for name, sm in (("static_stagger", st_s), ("continuous_stagger", ct_s),
                     ("static_burst", st_b), ("continuous_burst", ct_b)):
        P(f"== sched-{name} ==")
        P(f"makespan_s {sm['makespan_s']:.4f} mean_latency_s {sm['mean_latency_s']:.4f} "
          f"p95_latency_s {sm['p95_latency_s']:.4f} mean_ttft_s {sm['mean_ttft_s']:.4f} "
          f"notes_per_s {sm['notes_per_s']:.4f} tokens_per_s {sm['tokens_per_s']:.4f} "
          f"format {sm['format']} all {sm['all']} stopped {sm['stopped']} mean_new {sm['mean_new_grade']} oom {sm['oom']}")
    P("== inject ==")
    P(f"honest format {hon['format']} all {hon['all']} stopped {hon['stopped']} "
      f"mean_new {hon['mean_new']} makespan_s {hon['makespan_s']:.4f} "
      f"tokens_per_s {hon['tokens_per_s']:.4f} reserved_bytes {hon['reserved_bytes']}")
    P(f"swap format {swp['format']} all {swp['all']} stopped {swp['stopped']} "
      f"mean_new {swp['mean_new']} makespan_s {swp['makespan_s']:.4f} "
      f"tokens_per_s {swp['tokens_per_s']:.4f} reserved_bytes {swp['reserved_bytes']}")
    P("== try-api ==")
    P(f"status {api['status']} wait_s {api['wait_s']:.4f} format {api['format']} finish {api['finish']} "
      f"usage {api['usage']} stream_ttft_s {api['stream_ttft_s']:.4f} "
      f"stream_total_s {api['stream_total_s']:.4f} stream_chunks {api['stream_chunks']}")
    P("== try-multimodel ==")
    P(f"rss_one {mm['rss_one']} rss_two {mm['rss_two']} delta {mm['delta']} "
      f"weight_bytes {mm['weight_bytes']} rss_after_drop {mm['rss_after_drop']}")
    P("== try-cost ==")
    P(f"mean_prompt_tokens {cost['mean_prompt_tokens']:.2f} prefill_ms_per_tok {cost['prefill_ms_per_tok']:.4f} "
      f"decode_ms_per_tok {cost['decode_ms_per_tok']:.4f} estimate_total_s {cost['estimate_total_s']:.4f} "
      f"measured_per_note_s {cost['measured_per_note_s']:.4f} ratio {cost['ratio']:.4f} "
      f"flops_prefill {cost['flops_prefill']:.0f} flops_decode {cost['flops_decode']:.0f} "
      f"cpu_usd_64notes {cost['cpu_usd_64notes']:.6f} usd_per_hour {cost['usd_per_hour']}")

    # figures
    # 1. latency vs batch
    f, ax = fig(6, 3.6)
    xs = [r["batch"] for r in sweep]
    ax.plot(xs, [r["mean_latency_s"]*1e3 for r in sweep], **dict(color=PALETTE[0], ls="-", marker="o"), label="Mean request latency")
    ax.plot(xs, [r["mean_ttft_s"]*1e3 for r in sweep], **dict(color=PALETTE[1], ls="--", marker="s"), label="Mean TTFT")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Milliseconds (CPU)")
    ax.set_xticks(xs)
    ax.legend()
    save(f, 57, "latency_vs_batch")

    f, ax = fig(6, 3.6)
    ax.plot(xs, [r["notes_per_s"] for r in sweep], **dict(color=PALETTE[0], ls="-", marker="o"), label="Notes / s")
    ax.plot(xs, [r["tokens_per_s"] for r in sweep], **dict(color=PALETTE[2], ls=":", marker="^"), label="Tokens / s")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Throughput (CPU)")
    ax.set_xticks(xs)
    ax.legend()
    save(f, 57, "throughput_vs_batch")

    # 2. kv vs no-kv times (16 notes)
    f, ax = fig(6, 3.6)
    labels = ["Total, 16 notes", "Mean TTFT"]
    kv_y = [kv16["total_s"], kv16["mean_ttft_s"]]
    no_y = [nokv["total_s"], nokv["mean_ttft_s"]]
    import numpy as np
    x = np.arange(2)
    w = 0.35
    ax.bar(x - w/2, kv_y, w, label="Paged KV", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, no_y, w, label="Re-prefill, no KV", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labels)
    ax.set_ylabel("Seconds (CPU)")
    ax.legend()
    save(f, 57, "kv_vs_nokv")

    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [kv16["mean_decode_ms"], nokv["mean_decode_ms"]],
           color=[PALETTE[0], PALETTE[1]], hatch=[HATCH[0], HATCH[1]])
    ax.set_xticks([0, 1], ["Paged KV, decode step", "Re-prefill, later step"])
    ax.set_ylabel("Milliseconds (CPU)")
    save(f, 57, "decode_step_ms")

    # 3. scheduler comparison
    f, ax = fig(6.2, 3.6)
    names = ["Static,\nstaggered", "Continuous,\nstaggered", "Static,\nburst", "Continuous,\nburst"]
    lats = [st_s["mean_latency_s"], ct_s["mean_latency_s"], st_b["mean_latency_s"], ct_b["mean_latency_s"]]
    spans = [st_s["makespan_s"], ct_s["makespan_s"], st_b["makespan_s"], ct_b["makespan_s"]]
    x = np.arange(4)
    ax.bar(x - w/2, lats, w, label="Mean latency", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, spans, w, label="Makespan", color=PALETTE[2], hatch=HATCH[2])
    ax.set_xticks(x, names)
    ax.set_ylabel("Seconds (CPU)")
    ax.legend()
    save(f, 57, "scheduler_latency")

    f, ax = fig(6.2, 3.6)
    tps = [st_s["tokens_per_s"], ct_s["tokens_per_s"], st_b["tokens_per_s"], ct_b["tokens_per_s"]]
    ax.bar(x, tps, color=PALETTE[0], hatch=HATCH[0])
    ax.set_xticks(x, names)
    ax.set_ylabel("Output tokens / s (CPU)")
    save(f, 57, "scheduler_throughput")

    # 4. SOAP honesty vs inject
    f, ax = fig(6.4, 3.6)
    labs = ["PyTorch\ngenerate", "Paged KV\nengine, 64", "Continuous\nhonest, 16", "Page-table\nswap, 16"]
    fmts = [pt["format"], kv["format"], hon["format"], swp["format"]]
    stops = [pt["stopped"], kv["stopped"], hon["stopped"], swp["stopped"]]
    x = np.arange(4)
    ax.bar(x - w/2, fmts, w, label="Format", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, stops, w, label="Stop rate", color=PALETTE[3], hatch=HATCH[3])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 57, "runtime_format")

    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["format"], swp["format"]], color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Honest page table", "Swapped page table"])
    ax.set_ylabel("SOAP format")
    ax.set_ylim(0, 1.05)
    save(f, 57, "inject_format")

    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["tokens_per_s"], swp["tokens_per_s"]], color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Honest page table", "Swapped page table"])
    ax.set_ylabel("Output tokens / s (CPU)")
    save(f, 57, "inject_throughput")

    # 5. API stream vs wait
    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [api["wait_s"], api["stream_ttft_s"]], color=[PALETTE[0], PALETTE[1]], hatch=[HATCH[0], HATCH[1]])
    ax.set_xticks([0, 1], ["Non-stream wait", "Stream time to first event"])
    ax.set_ylabel("Seconds (CPU)")
    save(f, 57, "stream_vs_wait")

    # 6. cost estimate vs measured
    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [cost["estimate_total_s"], cost["measured_per_note_s"]],
           color=[PALETTE[2], PALETTE[0]], hatch=[HATCH[2], HATCH[0]])
    ax.set_xticks([0, 1], ["Estimate from rates", "Measured per note"])
    ax.set_ylabel("Seconds (CPU)")
    save(f, 57, "cost_estimate")

    # 7. multi-model RSS
    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [mm["rss_one"]/1e6, mm["rss_two"]/1e6], color=[PALETTE[0], PALETTE[1]], hatch=[HATCH[0], HATCH[1]])
    ax.set_xticks([0, 1], ["One weight copy", "Two weight copies"])
    ax.set_ylabel("Process RSS, MB")
    save(f, 57, "multimodel_rss")

    # score rows
    rows_out = []
    def add(metric, value, unit, note):
        rows_out.append({"chapter": 57, "metric": metric, "value": value, "unit": unit, "note": note})
    add("pt_format", pt["format"], "frac", "SOAP format, PyTorch generate")
    add("pt_all", pt["all"], "frac", "SOAP all-fields, PyTorch generate")
    add("pt_stop", pt["stopped"], "frac", "Stop rate, PyTorch generate")
    add("kv_format", kv["format"], "frac", "SOAP format, paged KV engine, 64 notes")
    add("kv_all", kv["all"], "frac", "SOAP all-fields, paged KV engine")
    add("kv_stop", kv["stopped"], "frac", "Stop rate, paged KV engine")
    add("kv_total_s", kv["total_s"], "s", "64-note generation time, paged KV, CPU")
    add("kv_mean_ttft_s", kv["mean_ttft_s"], "s", "Mean TTFT, paged KV, CPU")
    add("kv_mean_prefill_ms", kv["mean_prefill_ms"], "ms", "Mean prefill, paged KV, CPU")
    add("kv_mean_decode_ms", kv["mean_decode_ms"], "ms", "Mean decode step, paged KV, CPU")
    add("nokv16_total_s", nokv["total_s"], "s", "16-note generation without KV, CPU")
    add("kv16_total_s", kv16["total_s"], "s", "16-note generation with paged KV, CPU")
    add("kv16_speedup", nokv["total_s"]/kv16["total_s"], "x", "No-KV / KV wall time, 16 notes, CPU")
    add("kv_bytes_per_token", foot["kv_bytes_per_token"], "bytes", "fp32 K+V bytes per token")
    for row in sweep:
        add(f"batch{row['batch']}_mean_latency_s", row["mean_latency_s"], "s", f"Mean latency at batch {row['batch']}, CPU")
        add(f"batch{row['batch']}_notes_per_s", row["notes_per_s"], "notes/s", f"Notes per second at batch {row['batch']}, CPU")
    add("cont_stagger_makespan_s", ct_s["makespan_s"], "s", "Continuous batching makespan, staggered arrivals, CPU")
    add("static_stagger_makespan_s", st_s["makespan_s"], "s", "Static batching makespan, staggered arrivals, CPU")
    add("cont_stagger_mean_latency_s", ct_s["mean_latency_s"], "s", "Continuous mean latency, staggered, CPU")
    add("static_stagger_mean_latency_s", st_s["mean_latency_s"], "s", "Static mean latency, staggered, CPU")
    add("inject_honest_format", hon["format"], "frac", "SOAP format, honest page tables")
    add("inject_swap_format", swp["format"], "frac", "SOAP format after swapping two page tables")
    add("inject_reserved_bytes", hon["reserved_bytes"], "bytes", "Reserved KV pool bytes, honest and swapped share this cap")
    add("api_wait_s", api["wait_s"], "s", "Non-stream /v1/chat/completions wait, CPU")
    add("api_stream_ttft_s", api["stream_ttft_s"], "s", "Stream time to first SSE event, CPU")
    add("api_format", api["format"], "frac", "SOAP format of the non-stream API note")
    add("multimodel_rss_delta", mm["delta"], "bytes", "RSS delta of a second weight copy")
    add("cost_ratio", cost["ratio"], "x", "Estimated per-note time / measured per-note time")
    add("cpu_usd_64notes", cost["cpu_usd_64notes"], "USD", "Illustrative CPU-hour cost of 64 notes at $0.08/h")

    (ROOT / "ch57" / "score_rows.json").write_text(json.dumps(rows_out, indent=2))
    P(f"== report rows {len(rows_out)} figures {len(list(FIGDIR.glob('*.png')))}")
    # aspects
    from PIL import Image
    for p in sorted(FIGDIR.glob("*.png")):
        im = Image.open(p)
        a = im.size[0] / im.size[1]
        P(f"== fig {p.name} {im.size[0]}x{im.size[1]} aspect {a:.3f}")
        if not (0.45 <= a <= 2.4):
            P(f"== fig-aspect-BAD {p.name}")

    text = "\n".join(out) + "\n"
    (ROOT / "ch57" / "OUTPUT.txt").write_text(text)
    print("REPORT_OK", len(rows_out))

if __name__ == "__main__":
    main()
