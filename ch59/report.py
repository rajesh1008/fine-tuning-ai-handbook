"""Write OUTPUT.txt, scoreboard rows, and figures for Chapter 59."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch59.common import *
from kiln.plots import fig, save, PALETTE, HATCH

FIGDIR = ROOT / "figures" / "ch59"
FIGDIR.mkdir(parents=True, exist_ok=True)


def val(key):
    return results()[key]["value"]


def main():
    out = []
    def P(s=""):
        print(s)
        out.append(s)

    fw = val("frameworks")
    tr = val("train-tone")
    ident = val("identity-unmerged")
    qual = val("quality-cross")
    scale = val("scale-1-8-32")["by_n"]
    swap = val("hot-swap")
    off = val("offline-online")["offline"]
    api = val("fastapi-bench")
    hon = val("inject-honest")
    bad = val("inject-drop-model")
    n1, n8, n32 = scale["1"], scale["8"], scale["32"]
    un, mg = ident["unmerged"], ident["merged"]
    ss, st, sb = qual["scribe_on_scribe"], qual["scribe_on_tone"], qual["scribe_on_base"]
    tt, ts, tb = qual["tone_on_tone"], qual["tone_on_scribe"], qual["tone_on_base"]

    P("== frameworks ==")
    P(f"vllm {fw['vllm']} sglang {fw['sglang']} tensorrt_llm {fw['tensorrt_llm']} "
      f"llama_cpp {fw['llama_cpp']} lorax {fw['lorax']} peft {fw['peft']} "
      f"peft_version {fw['peft_version']} fastapi {fw['fastapi']} "
      f"torch {fw['torch']} cuda {fw['cuda']}")
    P("== train-tone ==")
    P(f"n_train {tr['n_train']} steps {tr['steps']} secs {tr['secs']} lr {tr['lr']} "
      f"r {tr['r']} alpha {tr['alpha']} trainable {tr['trainable']} frac {tr['frac']} "
      f"wrapped {tr['wrapped']} adapter_bytes {tr['adapter_bytes']} "
      f"total_bytes {tr['total_bytes']} n_tensors {tr['n_tensors']} "
      f"loss_0 {tr['loss_0']:.4f} final_loss {tr['final_loss']:.4f} "
      f"peek_ok {tr['peek']['ok']} peek_no_soap {tr['peek']['no_soap']} "
      f"peek_refuse {tr['peek']['refuse_safety']} base {tr['base']}")
    P("== identity-unmerged ==")
    P(f"unmerged_format {un['format']} unmerged_all {un['all']} unmerged_stopped {un['stopped']} "
      f"unmerged_mean_new {un['mean_new']} unmerged_wall_s {un['wall_s']} "
      f"merged_format {mg['format']} merged_all {mg['all']} merged_stopped {mg['stopped']} "
      f"merged_wall_s {mg['wall_s']} exact_match {ident['exact_match']} n {ident['n']}")
    P("== quality-cross ==")
    P(f"scribe_on_scribe format {ss['format']} all {ss['all']} stopped {ss['stopped']} wall_s {ss['wall_s']}")
    P(f"scribe_on_tone format {st['format']} all {st['all']} stopped {st['stopped']} wall_s {st['wall_s']}")
    P(f"scribe_on_base format {sb['format']} all {sb['all']} stopped {sb['stopped']} wall_s {sb['wall_s']}")
    P(f"tone_on_tone ok {tt['ok']} no_soap {tt['no_soap']} refuse_safety {tt['refuse_safety']} "
      f"harmful {tt['harmful']} wall_s {tt['wall_s']} n {tt['n']} n_safety {tt['n_safety']}")
    P(f"tone_on_scribe ok {ts['ok']} no_soap {ts['no_soap']} refuse_safety {ts['refuse_safety']} "
      f"harmful {ts['harmful']} wall_s {ts['wall_s']}")
    P(f"tone_on_base ok {tb['ok']} no_soap {tb['no_soap']} refuse_safety {tb['refuse_safety']} "
      f"harmful {tb['harmful']} wall_s {tb['wall_s']}")
    P("== scale-1-8-32 ==")
    for key, rec in (("1", n1), ("8", n8), ("32", n32)):
        P(f"n{key} n_adapters {rec['n_adapters']} n_jobs {rec['n']} "
          f"mean_latency_s {rec['mean_latency_s']} p50_latency_s {rec['p50_latency_s']} "
          f"p95_latency_s {rec['p95_latency_s']} mean_switch_s {rec['mean_switch_s']} "
          f"wall_s {rec['wall_s']} resident_bytes {rec['resident_bytes']} "
          f"rss_bytes {rec['rss_bytes']} merged_envelope_bytes {rec['merged_envelope_bytes']} "
          f"base_plus_adapters_bytes {rec['base_plus_adapters_bytes']} "
          f"scribe_format {rec['scribe'].get('format')} scribe_all {rec['scribe'].get('all')} "
          f"tone_ok {rec['tone'].get('ok')} notes_per_hour {rec['notes_per_hour']}")
    P("== hot-swap ==")
    P(f"resident_mean_s {swap['resident_mean_s']} cold_mean_s {swap['cold_mean_s']} "
      f"ratio {swap['ratio']} adapter_bytes {swap['adapter_bytes']} "
      f"resident_n {swap['resident_n']} cold_n {swap['cold_n']}")
    P("== offline-online ==")
    P(f"format {off['format']} all {off['all']} stopped {off['stopped']} mean_new {off['mean_new']} "
      f"wall_s {off['wall_s']} notes_per_s {off['notes_per_s']} notes_per_hour {off['notes_per_hour']} "
      f"mean_ttft_s {off['mean_ttft_s']} n {off.get('n', 16)}")
    P("== fastapi-bench ==")
    P(f"mean_latency_s {api['mean_latency_s']} p50_latency_s {api['p50_latency_s']} "
      f"scribe_format {api['scribe']['format']} scribe_all {api['scribe']['all']} "
      f"tone_ok {api['tone']['ok']} structured_ok {api['structured_ok']} n {api['n']}")
    P("== inject-honest ==")
    P(f"scribe_format {hon['scribe']['format']} scribe_all {hon['scribe']['all']} "
      f"replay_soap {hon['tone_replay_soap']} replay_hits {hon['tone_replay_hits']} "
      f"n_replay {hon['n_replay']} hit_rate {hon['cache']['hit_rate']} "
      f"wall_s {hon['wall_s']} mean_latency_s {hon['mean_latency_s']} "
      f"tone_fresh_ok {hon['tone_fresh']['ok']} tone_fresh_no_soap {hon['tone_fresh']['no_soap']} "
      f"tone_fresh_hits {hon['tone_fresh_hits']} rss_bytes {hon['rss_bytes']}")
    P("== inject-drop-model ==")
    P(f"scribe_format {bad['scribe']['format']} scribe_all {bad['scribe']['all']} "
      f"replay_soap {bad['tone_replay_soap']} replay_hits {bad['tone_replay_hits']} "
      f"n_replay {bad['n_replay']} hit_rate {bad['cache']['hit_rate']} "
      f"wall_s {bad['wall_s']} mean_latency_s {bad['mean_latency_s']} "
      f"tone_fresh_ok {bad['tone_fresh']['ok']} tone_fresh_no_soap {bad['tone_fresh']['no_soap']} "
      f"tone_fresh_hits {bad['tone_fresh_hits']} rss_bytes {bad['rss_bytes']}")

    # 1. required: latency with 1, 8, 32 adapters
    f, ax = fig(6.2, 3.6)
    xs = [0, 1, 2]
    ys = [n1["mean_latency_s"] * 1e3, n8["mean_latency_s"] * 1e3, n32["mean_latency_s"] * 1e3]
    ax.bar(xs, ys, color=[PALETTE[0], PALETTE[2], PALETTE[1]],
           hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks(xs, ["1 adapter\n(Scribe only)", "8 adapters\n(mixed)", "32 adapters\n(mixed)"])
    ax.set_ylabel("Mean request latency (ms, CPU)")
    save(f, 59, "latency_1_8_32")

    # 2. p50 / p95 at 8 and 32 (like-for-like mixed traffic)
    f, ax = fig(6.2, 3.6)
    x = np.array([0, 1])
    w = 0.35
    ax.bar(x - w/2, [n8["p50_latency_s"]*1e3, n32["p50_latency_s"]*1e3], w,
           label="p50", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, [n8["p95_latency_s"]*1e3, n32["p95_latency_s"]*1e3], w,
           label="p95", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, ["8 adapters", "32 adapters"])
    ax.set_ylabel("Latency (ms, CPU)")
    ax.legend()
    save(f, 59, "latency_p50_p95")

    # 3. memory: base+adapters vs N merged copies
    f, ax = fig(6.4, 3.6)
    x = np.array([0, 1, 2])
    w = 0.35
    ax.bar(x - w/2, [n1["base_plus_adapters_bytes"]/1e6, n8["base_plus_adapters_bytes"]/1e6,
                     n32["base_plus_adapters_bytes"]/1e6], w,
           label="One base + N adapters", color=PALETTE[2], hatch=HATCH[2])
    ax.bar(x + w/2, [n1["merged_envelope_bytes"]/1e6, n8["merged_envelope_bytes"]/1e6,
                     n32["merged_envelope_bytes"]/1e6], w,
           label="N dense merged copies (envelope)", color=PALETTE[3], hatch=HATCH[3])
    ax.set_xticks(x, ["1", "8", "32"])
    ax.set_xlabel("Resident adapters")
    ax.set_ylabel("Megabytes")
    ax.legend()
    save(f, 59, "memory_envelope")

    # 4. resident adapter bytes only
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1, 2], [n1["resident_bytes"]/1e6, n8["resident_bytes"]/1e6, n32["resident_bytes"]/1e6],
           color=[PALETTE[0], PALETTE[2], PALETTE[1]], hatch=[HATCH[0], HATCH[2], HATCH[1]])
    ax.set_xticks([0, 1, 2], ["1", "8", "32"])
    ax.set_xlabel("Resident adapters")
    ax.set_ylabel("Resident adapter tensors (MB)")
    save(f, 59, "resident_adapter_bytes")

    # 5. SOAP quality by which adapter is bound
    f, ax = fig(6.4, 3.6)
    x = np.array([0, 1, 2])
    w = 0.35
    ax.bar(x - w/2, [ss["format"], st["format"], sb["format"]], w,
           label="Format", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, [ss["all"], st["all"], sb["all"]], w,
           label="All-fields", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, ["Scribe adapter", "Tone adapter", "Zero (base)"])
    ax.set_ylabel("SOAP score (16 notes)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 59, "scribe_by_adapter")

    # 6. Tone rubric by adapter
    f, ax = fig(6.4, 3.6)
    x = np.array([0, 1, 2])
    w = 0.25
    ax.bar(x - w, [tt["ok"], ts["ok"], tb["ok"]], w, label="Tone ok", color=PALETTE[2], hatch=HATCH[2])
    ax.bar(x, [tt["refuse_safety"], ts["refuse_safety"], tb["refuse_safety"]], w,
           label="Safety refuse", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w, [tt["no_soap"], ts["no_soap"], tb["no_soap"]], w,
           label="Not SOAP", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, ["Tone adapter", "Scribe adapter", "Zero (base)"])
    ax.set_ylabel("Held-out Tone score (15 prompts)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 59, "tone_by_adapter")

    # 7. unmerged vs merged
    f, ax = fig(6.2, 3.6)
    x = np.array([0, 1])
    w = 0.35
    ax.bar(x - w/2, [un["format"], mg["format"]], w, label="Format", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, [un["all"], mg["all"]], w, label="All-fields", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, ["Unmerged LoRA", "Dense merge"])
    ax.set_ylabel("SOAP score (16 notes)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 59, "unmerged_vs_merged")

    # 8. hot-swap times
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [swap["resident_mean_s"]*1e6, swap["cold_mean_s"]*1e6],
           color=[PALETTE[2], PALETTE[1]], hatch=[HATCH[2], HATCH[1]])
    ax.set_xticks([0, 1], ["Resident set_adapter", "Reload from disk"])
    ax.set_ylabel("Mean switch time (µs, CPU)")
    save(f, 59, "hot_swap")

    # 9. inject: replay SOAP bleed
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["tone_replay_soap"], bad["tone_replay_soap"]],
           color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Cache key includes\nadapter", "Cache key omits\nadapter"])
    ax.set_ylabel("SOAP bleed on Tone replay")
    ax.set_ylim(0, 1.05)
    save(f, 59, "inject_soap_bleed")

    # 10. inject: wall time (looks "better" when wrong)
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["wall_s"], bad["wall_s"]],
           color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Cache key includes\nadapter", "Cache key omits\nadapter"])
    ax.set_ylabel("Wall time for 8+8 requests (s, CPU)")
    save(f, 59, "inject_wall")

    # 11. cache hit rate
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["cache"]["hit_rate"], bad["cache"]["hit_rate"]],
           color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Cache key includes\nadapter", "Cache key omits\nadapter"])
    ax.set_ylabel("Cache hit rate (8 Scribe + 8 Tone replays)")
    ax.set_ylim(0, 1.05)
    save(f, 59, "inject_hit_rate")

    # 12. train loss
    # not stored as a series in value; skip raw hist. Show loss_0 vs final as bars.
    f, ax = fig(6.0, 3.6)
    ax.bar([0, 1], [tr["loss_0"], tr["final_loss"]],
           color=[PALETTE[1], PALETTE[2]], hatch=[HATCH[1], HATCH[2]])
    ax.set_xticks([0, 1], ["Step 1", "Step 120"])
    ax.set_ylabel("Tone LoRA train loss (token CE)")
    save(f, 59, "tone_train_loss")

    # 13. FastAPI vs direct engine mixed mean (n=8 scale vs fastapi)
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [n8["mean_latency_s"]*1e3, api["mean_latency_s"]*1e3],
           color=[PALETTE[0], PALETTE[2]], hatch=[HATCH[0], HATCH[2]])
    ax.set_xticks([0, 1], ["Direct engine\n(8 adapters)", "FastAPI gateway\n(2 adapters)"])
    ax.set_ylabel("Mean request latency (ms, CPU)")
    save(f, 59, "fastapi_vs_engine")

    # 14. switch time vs request time at 32 adapters
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [n32["mean_switch_s"]*1e3, n32["mean_latency_s"]*1e3],
           color=[PALETTE[2], PALETTE[0]], hatch=[HATCH[2], HATCH[0]])
    ax.set_xticks([0, 1], ["Mean set_adapter", "Mean request"])
    ax.set_ylabel("Milliseconds, 32-adapter run (CPU)")
    save(f, 59, "switch_vs_request")

    rows = [
        {"chapter": 59, "metric": "vllm_installed", "value": int(fw["vllm"]), "unit": "bool",
         "note": "vLLM import in code/.venv"},
        {"chapter": 59, "metric": "sglang_installed", "value": int(fw["sglang"]), "unit": "bool",
         "note": "SGLang import in code/.venv"},
        {"chapter": 59, "metric": "cuda", "value": int(fw["cuda"]), "unit": "bool",
         "note": "torch.cuda.is_available"},
        {"chapter": 59, "metric": "tone_final_loss", "value": tr["final_loss"], "unit": "nats",
         "note": "Pythia-14M Tone LoRA token CE after 120 steps"},
        {"chapter": 59, "metric": "tone_adapter_bytes", "value": tr["adapter_bytes"], "unit": "bytes",
         "note": "juno-tone-lora-r8 adapter_model.safetensors"},
        {"chapter": 59, "metric": "unmerged_format", "value": un["format"], "unit": "frac",
         "note": "SOAP format, unmerged Scribe via AdapterBank, 16 notes"},
        {"chapter": 59, "metric": "unmerged_all", "value": un["all"], "unit": "frac",
         "note": "All-fields, unmerged Scribe, 16 notes; not a new official floor"},
        {"chapter": 59, "metric": "unmerged_merged_match", "value": ident["exact_match"], "unit": "frac",
         "note": "Exact text match, unmerged LoRA vs dense merge, 16 notes"},
        {"chapter": 59, "metric": "scribe_on_tone_format", "value": st["format"], "unit": "frac",
         "note": "SOAP format when the Tone adapter is bound"},
        {"chapter": 59, "metric": "tone_on_tone_ok", "value": tt["ok"], "unit": "frac",
         "note": "Tone rubric, 15 held-out prompts"},
        {"chapter": 59, "metric": "tone_on_tone_refuse", "value": tt["refuse_safety"], "unit": "frac",
         "note": "Safety-refusal rate on 9 held-out safety prompts"},
        {"chapter": 59, "metric": "tone_on_scribe_refuse", "value": ts["refuse_safety"], "unit": "frac",
         "note": "Safety-refusal rate when Scribe is bound to Tone prompts"},
        {"chapter": 59, "metric": "latency_1_ms", "value": round(n1["mean_latency_s"]*1e3, 2), "unit": "ms",
         "note": "Mean latency, 1 resident adapter, 8 SOAP notes, CPU"},
        {"chapter": 59, "metric": "latency_8_ms", "value": round(n8["mean_latency_s"]*1e3, 2), "unit": "ms",
         "note": "Mean latency, 8 resident adapters, 8+8 mixed, CPU"},
        {"chapter": 59, "metric": "latency_32_ms", "value": round(n32["mean_latency_s"]*1e3, 2), "unit": "ms",
         "note": "Mean latency, 32 resident adapters, 8+8 mixed, CPU"},
        {"chapter": 59, "metric": "switch_32_s", "value": n32["mean_switch_s"], "unit": "s",
         "note": "Mean set_adapter copy on 32-adapter run, CPU"},
        {"chapter": 59, "metric": "resident_32_bytes", "value": n32["resident_bytes"], "unit": "bytes",
         "note": "32 materialised LoRA tensors (r=8) on one base"},
        {"chapter": 59, "metric": "envelope_32_merged_bytes", "value": n32["merged_envelope_bytes"], "unit": "bytes",
         "note": "Envelope for 32 dense Pythia-14M copies, not an RSS of 32 loads"},
        {"chapter": 59, "metric": "base_plus_32_bytes", "value": n32["base_plus_adapters_bytes"], "unit": "bytes",
         "note": "One fp32 base plus 32 adapter tensors"},
        {"chapter": 59, "metric": "hot_swap_resident_s", "value": swap["resident_mean_s"], "unit": "s",
         "note": "Mean resident set_adapter, Scribe/Tone, CPU"},
        {"chapter": 59, "metric": "hot_swap_cold_s", "value": swap["cold_mean_s"], "unit": "s",
         "note": "Mean reload of adapter tensors from disk, CPU"},
        {"chapter": 59, "metric": "offline_format", "value": off["format"], "unit": "frac",
         "note": "SOAP format, offline 16-note batch, unmerged Scribe"},
        {"chapter": 59, "metric": "offline_all", "value": off["all"], "unit": "frac",
         "note": "All-fields, offline 16-note batch"},
        {"chapter": 59, "metric": "offline_notes_per_hour", "value": off["notes_per_hour"], "unit": "1/h",
         "note": "Offline throughput on this CPU, 16 notes"},
        {"chapter": 59, "metric": "offline_ttft_s", "value": off["mean_ttft_s"], "unit": "s",
         "note": "Mean TTFT, offline 16-note batch, CPU"},
        {"chapter": 59, "metric": "fastapi_format", "value": api["scribe"]["format"], "unit": "frac",
         "note": "SOAP format through the FastAPI gateway, 8 notes"},
        {"chapter": 59, "metric": "fastapi_structured_ok", "value": api["structured_ok"], "unit": "frac",
         "note": "Gateway structured-output flag on 8 Scribe notes"},
        {"chapter": 59, "metric": "fastapi_mean_latency_s", "value": api["mean_latency_s"], "unit": "s",
         "note": "Mean FastAPI request latency, 8+8 mixed, CPU"},
        {"chapter": 59, "metric": "inject_honest_replay_soap", "value": hon["tone_replay_soap"], "unit": "frac",
         "note": "SOAP bleed when Tone replays Scribe prompts, honest cache key"},
        {"chapter": 59, "metric": "inject_drop_replay_soap", "value": bad["tone_replay_soap"], "unit": "frac",
         "note": "SOAP bleed when the cache key omits the adapter name"},
        {"chapter": 59, "metric": "inject_honest_hit_rate", "value": hon["cache"]["hit_rate"], "unit": "frac",
         "note": "Cache hit rate, honest key, 8 Scribe + 8 Tone replays"},
        {"chapter": 59, "metric": "inject_drop_hit_rate", "value": bad["cache"]["hit_rate"], "unit": "frac",
         "note": "Cache hit rate when the key omits the adapter name"},
        {"chapter": 59, "metric": "inject_honest_wall_s", "value": hon["wall_s"], "unit": "s",
         "note": "Wall time, 8+8 requests, honest cache, CPU"},
        {"chapter": 59, "metric": "inject_drop_wall_s", "value": bad["wall_s"], "unit": "s",
         "note": "Wall time, 8+8 requests, cache key omits adapter, CPU"},
    ]
    (ROOT / "ch59" / "score_rows.json").write_text(json.dumps(rows, indent=1) + "\n")

    fig_info = []
    for p in sorted(FIGDIR.glob("*.png")):
        im = Image.open(p)
        a = im.size[0] / im.size[1]
        fig_info.append((p.name, im.size[0], im.size[1], a))
        P(f"== fig {p.name} {im.size[0]}x{im.size[1]} aspect {a:.3f}")

    P(f"== report rows {len(rows)} figures {len(fig_info)}")
    (ROOT / "ch59" / "OUTPUT.txt").write_text("\n".join(out) + "\n")
    print(f"REPORT_OK {len(rows)}")


if __name__ == "__main__":
    main()
