"""Write OUTPUT.txt, scoreboard rows, and figures for Chapter 58."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch58.common import *
from kiln.plots import fig, save, PALETTE, HATCH

FIGDIR = ROOT / "figures" / "ch58"
FIGDIR.mkdir(parents=True, exist_ok=True)


def val(key):
    return results()[key]["value"]


def main():
    out = []
    def P(s=""):
        print(s)
        out.append(s)

    ident = val("identity-3x16")
    fp32 = val("grade-fp32-16")
    pref = val("grade-prefix-16")
    fp16 = val("grade-fp16-16")
    int8 = val("grade-int8-16")
    sim = val("kv-sim")
    rule = val("spec-rule")
    train = val("train-draft")
    unad = val("spec-unadapted-16")
    g1, g2, g4, g8 = (val(f"spec-trained-g{g}-16") for g in (1, 2, 4, 8))
    ng = val("spec-ngram2-16")
    conc = val("throughput-vs-concurrency")
    hon = val("inject-honest")
    accall = val("inject-accept-all")
    export = val("try-kv-export")
    off = val("try-offload")
    share = val("try-prefix-share-bytes")

    P("== identity ==")
    P(f"prefix_identity {ident['prefix_identity']} spec_identity {ident['spec_identity']} "
      f"shared_prefix {ident['shared_prefix']}")
    P("== grade-fp32-16 ==")
    P(f"format {fp32['format']} all {fp32['all']} stopped {fp32['stopped']} mean_new {fp32['mean_new']} "
      f"total_s {fp32['total_s']:.4f} mean_ttft_s {fp32['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {fp32['mean_prefill_ms']:.4f} mean_decode_ms {fp32['mean_decode_ms']:.4f} n {fp32['n']}")
    P("== grade-prefix-16 ==")
    P(f"format {pref['format']} all {pref['all']} stopped {pref['stopped']} mean_new {pref['mean_new']} "
      f"total_s {pref['total_s']:.4f} mean_ttft_s {pref['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {pref['mean_prefill_ms']:.4f} mean_decode_ms {pref['mean_decode_ms']:.4f} "
      f"mean_prefix_hit {pref['mean_prefix_hit']} mean_suffix_tokens {pref['mean_suffix_tokens']} "
      f"prefill_speedup {pref['prefill_speedup']} warm_s {pref['warm_s']} shared_prefix {pref['shared_prefix']}")
    P("== grade-fp16-16 ==")
    P(f"format {fp16['format']} all {fp16['all']} stopped {fp16['stopped']} mean_new {fp16['mean_new']} "
      f"total_s {fp16['total_s']:.4f} mean_ttft_s {fp16['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {fp16['mean_prefill_ms']:.4f} mean_decode_ms {fp16['mean_decode_ms']:.4f} "
      f"block_bytes {fp16['block_bytes']} reserved_bytes {fp16['reserved_bytes']}")
    P("== grade-int8-16 ==")
    P(f"format {int8['format']} all {int8['all']} stopped {int8['stopped']} mean_new {int8['mean_new']} "
      f"total_s {int8['total_s']:.4f} mean_ttft_s {int8['mean_ttft_s']:.4f} "
      f"mean_prefill_ms {int8['mean_prefill_ms']:.4f} mean_decode_ms {int8['mean_decode_ms']:.4f} "
      f"block_bytes {int8['block_bytes']} reserved_bytes {int8['reserved_bytes']}")
    P("== kv-sim ==")
    P(f"weight_fp32 {sim['weight_fp32']} seq {sim['seq']} n_req {sim['n_req']} prefix {sim['prefix']}")
    for r in sim["rows"]:
        P(f"{r['name']} one={r['bytes_one']} n16={r['bytes_n']} n16_prefix46={r['bytes_prefix']}")
    P("== spec-rule ==")
    P(f"rule_ok {rule['rule_ok']}")
    P("== train-draft ==")
    P(f"params {train['params']} steps {train['steps']} batch {train['batch']} lr {train['lr']} "
      f"seed {train['seed']} loss_0 {train['loss_0']:.4f} final_loss {train['final_loss']:.4f} "
      f"bytes {train['bytes']} elapsed_s {train['elapsed_s']:.3f}")
    P("== spec-unadapted-16 ==")
    P(f"format {unad['format']} all {unad['all']} stopped {unad['stopped']} mean_new {unad['mean_new']} "
      f"total_s {unad['total_s']:.4f} accept_rate {unad['accept_rate']} match_greedy {unad['match_greedy']} "
      f"speedup {unad['speedup']} mean_draft_ms {unad['mean_draft_ms']:.4f} mean_verify_ms {unad['mean_verify_ms']:.4f}")
    for name, g in (("g1", g1), ("g2", g2), ("g4", g4), ("g8", g8)):
        P(f"== spec-trained-{name}-16 ==")
        P(f"gamma {g['gamma']} format {g['format']} all {g['all']} stopped {g['stopped']} "
          f"mean_new {g['mean_new']} total_s {g['total_s']:.4f} accept_rate {g['accept_rate']} "
          f"match_greedy {g['match_greedy']} speedup {g['speedup']} proposed {g['proposed']} "
          f"accepted {g['accepted']} mean_draft_ms {g['mean_draft_ms']:.4f} "
          f"mean_verify_ms {g['mean_verify_ms']:.4f} verify_calls {g['verify_calls']}")
    P("== spec-ngram2-16 ==")
    P(f"format {ng['format']} all {ng['all']} stopped {ng['stopped']} mean_new {ng['mean_new']} "
      f"total_s {ng['total_s']:.4f} accept_rate {ng['accept_rate']} match_greedy {ng['match_greedy']} "
      f"speedup {ng['speedup']} ngram_hits {ng['ngram_hits']}")
    P("== throughput-vs-concurrency ==")
    for r in conc:
        P(f"concurrency {r['concurrency']} makespan_s {r['makespan_s']:.4f} "
          f"mean_latency_s {r['mean_latency_s']:.4f} mean_ttft_s {r['mean_ttft_s']:.4f} "
          f"notes_per_s {r['notes_per_s']:.4f} tokens_per_s {r['tokens_per_s']:.4f} "
          f"mean_new {r['mean_new']:.2f} format {r.get('format')} all {r.get('all')} oom {r['oom']}")
    P("== inject ==")
    P(f"honest format {hon['format']} all {hon['all']} stopped {hon['stopped']} "
      f"mean_new {hon['mean_new']} total_s {hon['total_s']:.4f} accept_rate {hon['accept_rate']} "
      f"tokens_per_s {hon['tokens_per_s']:.4f} reserved_bytes {hon['reserved_bytes']}")
    P(f"accept_all format {accall['format']} all {accall['all']} stopped {accall['stopped']} "
      f"mean_new {accall['mean_new']} total_s {accall['total_s']:.4f} accept_rate {accall['accept_rate']} "
      f"tokens_per_s {accall['tokens_per_s']:.4f} reserved_bytes {accall['reserved_bytes']}")
    P("== try-kv-export ==")
    P(" ".join(f"{k} {export[k]}" for k in export))
    P("== try-offload ==")
    P(" ".join(f"{k} {off[k]}" for k in off))
    P("== try-prefix-share-bytes ==")
    P(" ".join(f"{k} {share[k]}" for k in share))

    # figures
    w = 0.35
    # 1. throughput vs concurrency (required)
    f, ax = fig(6, 3.6)
    xs = [r["concurrency"] for r in conc]
    ax.plot(xs, [r["tokens_per_s"] for r in conc], color=PALETTE[0], ls="-", marker="o", label="Tokens / s")
    ax.plot(xs, [r["notes_per_s"] for r in conc], color=PALETTE[2], ls=":", marker="^", label="Notes / s")
    ax.set_xlabel("Max in-flight requests")
    ax.set_ylabel("Throughput (CPU)")
    ax.set_xticks(xs)
    ax.legend()
    save(f, 58, "throughput_vs_concurrency")

    f, ax = fig(6, 3.6)
    ax.plot(xs, [r["mean_latency_s"]*1e3 for r in conc], color=PALETTE[0], ls="-", marker="o", label="Mean latency")
    ax.plot(xs, [r["mean_ttft_s"]*1e3 for r in conc], color=PALETTE[1], ls="--", marker="s", label="Mean TTFT")
    ax.set_xlabel("Max in-flight requests")
    ax.set_ylabel("Milliseconds (CPU)")
    ax.set_xticks(xs)
    ax.legend()
    save(f, 58, "latency_vs_concurrency")

    # 2. prefix prefill
    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [fp32["mean_prefill_ms"], pref["mean_prefill_ms"]],
           color=[PALETTE[0], PALETTE[2]], hatch=[HATCH[0], HATCH[2]])
    ax.set_xticks([0, 1], ["Full prefill", "Prefix cache, suffix only"])
    ax.set_ylabel("Mean prefill, ms (CPU)")
    save(f, 58, "prefix_prefill")

    f, ax = fig(6, 3.6)
    ax.bar([0, 1], [fp32["mean_ttft_s"]*1e3, pref["mean_ttft_s"]*1e3],
           color=[PALETTE[0], PALETTE[2]], hatch=[HATCH[0], HATCH[2]])
    ax.set_xticks([0, 1], ["Full prefill", "Prefix cache, suffix only"])
    ax.set_ylabel("Mean TTFT, ms (CPU)")
    save(f, 58, "prefix_ttft")

    # 3. KV memory sim
    f, ax = fig(6.4, 3.6)
    names = [r["name"] for r in sim["rows"]]
    x = np.arange(len(names))
    ax.bar(x - w/2, [r["bytes_n"]/1e6 for r in sim["rows"]], w, label="16 seq, no share",
           color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, [r["bytes_prefix"]/1e6 for r in sim["rows"]], w, label="16 seq, 46-token prefix shared",
           color=PALETTE[2], hatch=HATCH[2])
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("KV bytes, MB")
    ax.legend()
    save(f, 58, "kv_memory")

    # 4. quant quality and time
    f, ax = fig(6.2, 3.6)
    labs = ["fp32 pages", "fp16 pages", "int8 pages"]
    fmts = [fp32["format"], fp16["format"], int8["format"]]
    alls = [fp32["all"], fp16["all"], int8["all"]]
    x = np.arange(3)
    ax.bar(x - w/2, fmts, w, label="Format", color=PALETTE[0], hatch=HATCH[0])
    ax.bar(x + w/2, alls, w, label="All-fields", color=PALETTE[1], hatch=HATCH[1])
    ax.set_xticks(x, labs)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 58, "kvquant_quality")

    f, ax = fig(6.2, 3.6)
    ax.bar(x, [fp32["total_s"], fp16["total_s"], int8["total_s"]],
           color=[PALETTE[0], PALETTE[1], PALETTE[3]], hatch=[HATCH[0], HATCH[1], HATCH[3]])
    ax.set_xticks(x, labs)
    ax.set_ylabel("16-note total, seconds (CPU)")
    save(f, 58, "kvquant_time")

    # 5. spec gamma
    trained = [g1, g2, g4, g8]
    gx = [g["gamma"] for g in trained]
    f, ax = fig(6, 3.6)
    ax.plot(gx, [g["accept_rate"] for g in trained], color=PALETTE[0], ls="-", marker="o", label="Trained 2-layer draft")
    ax.axhline(unad["accept_rate"], color=PALETTE[3], ls="--", label="Unadapted 2-layer slice")
    ax.axhline(ng["accept_rate"], color=PALETTE[2], ls=":", label="Prompt-lookup n=2")
    ax.set_xlabel("Draft tokens per verify, gamma")
    ax.set_ylabel("Acceptance rate")
    ax.set_xticks(gx)
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(f, 58, "spec_accept")

    f, ax = fig(6, 3.6)
    ax.plot(gx, [g["speedup"] for g in trained], color=PALETTE[0], ls="-", marker="o", label="Trained 2-layer draft")
    ax.axhline(unad["speedup"], color=PALETTE[3], ls="--", label="Unadapted 2-layer slice")
    ax.axhline(ng["speedup"], color=PALETTE[2], ls=":", label="Prompt-lookup n=2")
    ax.axhline(1.0, color="0.5", ls=":")
    ax.set_xlabel("Draft tokens per verify, gamma")
    ax.set_ylabel("Speedup vs greedy (CPU)")
    ax.set_xticks(gx)
    ax.legend()
    save(f, 58, "spec_speedup")

    # 6. wall clock comparison
    f, ax = fig(6.4, 3.6)
    labs2 = ["Greedy\nfp32", "Prefix\ncache", "Trained\nspec γ=4", "Unadapted\nslice", "Prompt\nlookup n=2"]
    times = [fp32["total_s"], pref["total_s"], g4["total_s"], unad["total_s"], ng["total_s"]]
    ax.bar(np.arange(5), times, color=[PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[3], PALETTE[4] if len(PALETTE)>4 else PALETTE[2]],
           hatch=[HATCH[0], HATCH[2], HATCH[1], HATCH[3], HATCH[4] if len(HATCH)>4 else HATCH[2]])
    ax.set_xticks(np.arange(5), labs2)
    ax.set_ylabel("16-note total, seconds (CPU)")
    save(f, 58, "runtime_total")

    f, ax = fig(6.4, 3.6)
    labs3 = ["Greedy", "Prefix", "Spec γ=4\nhonest", "Spec γ=4\naccept all", "fp16 KV", "int8 KV"]
    fm = [fp32["format"], pref["format"], hon["format"], accall["format"], fp16["format"], int8["format"]]
    ax.bar(np.arange(6), fm, color=PALETTE[0], hatch=HATCH[0])
    ax.set_xticks(np.arange(6), labs3)
    ax.set_ylabel("SOAP format")
    ax.set_ylim(0, 1.05)
    save(f, 58, "runtime_format")

    # 7. inject
    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["format"], accall["format"]], color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Honest verify", "Accept all drafts"])
    ax.set_ylabel("SOAP format")
    ax.set_ylim(0, 1.05)
    save(f, 58, "inject_format")

    f, ax = fig(6.2, 3.6)
    ax.bar([0, 1], [hon["tokens_per_s"], accall["tokens_per_s"]], color=[PALETTE[0], PALETTE[3]], hatch=[HATCH[0], HATCH[3]])
    ax.set_xticks([0, 1], ["Honest verify", "Accept all drafts"])
    ax.set_ylabel("Output tokens / s (CPU)")
    save(f, 58, "inject_throughput")

    # 8. KV export vs prefill
    f, ax = fig(6, 3.6)
    ax.bar([0, 1, 2], [export["prefill_ms"], export["save_s"]*1e3, export["envelope_transfer_s"]*1e3],
           color=[PALETTE[0], PALETTE[1], PALETTE[2]], hatch=[HATCH[0], HATCH[1], HATCH[2]])
    ax.set_xticks([0, 1, 2], ["Prefill, this CPU", "torch.save of KV", "10 Gbps envelope\n(not a NIC measurement)"])
    ax.set_ylabel("Milliseconds")
    save(f, 58, "kv_export")

    # scoreboard
    rows = [
        {"chapter": 58, "metric": "fp32_format", "value": fp32["format"], "unit": "frac", "note": "SOAP format, paged fp32, 16 notes"},
        {"chapter": 58, "metric": "fp32_all", "value": fp32["all"], "unit": "frac", "note": "All-fields, paged fp32, 16 notes"},
        {"chapter": 58, "metric": "fp32_total_s", "value": fp32["total_s"], "unit": "s", "note": "16-note greedy total, CPU"},
        {"chapter": 58, "metric": "fp32_prefill_ms", "value": fp32["mean_prefill_ms"], "unit": "ms", "note": "Mean prefill, CPU"},
        {"chapter": 58, "metric": "prefix_prefill_ms", "value": pref["mean_prefill_ms"], "unit": "ms", "note": "Mean suffix prefill with a 46-token prefix cache, CPU"},
        {"chapter": 58, "metric": "prefix_prefill_speedup", "value": pref["prefill_speedup"], "unit": "x", "note": "Prefill speedup from the shared 46-token prefix, CPU"},
        {"chapter": 58, "metric": "prefix_format", "value": pref["format"], "unit": "frac", "note": "SOAP format with prefix cache"},
        {"chapter": 58, "metric": "fp16_format", "value": fp16["format"], "unit": "frac", "note": "SOAP format, fp16 pages"},
        {"chapter": 58, "metric": "int8_format", "value": int8["format"], "unit": "frac", "note": "SOAP format, int8 pages"},
        {"chapter": 58, "metric": "int8_all", "value": int8["all"], "unit": "frac", "note": "All-fields, int8 pages"},
        {"chapter": 58, "metric": "int8_block_bytes", "value": int8["block_bytes"], "unit": "bytes", "note": "int8 block with per-token scales"},
        {"chapter": 58, "metric": "fp16_block_bytes", "value": fp16["block_bytes"], "unit": "bytes", "note": "fp16 block"},
        {"chapter": 58, "metric": "fp32_block_bytes", "value": 2*N_LAYERS*N_HEADS*BLOCK_SIZE*HEAD_DIM*4, "unit": "bytes", "note": "fp32 block"},
        {"chapter": 58, "metric": "draft_final_loss", "value": train["final_loss"], "unit": "nats", "note": "2-layer draft CE after 150 steps"},
        {"chapter": 58, "metric": "unadapted_accept", "value": unad["accept_rate"], "unit": "frac", "note": "Acceptance, unadapted 2-layer slice, gamma 4"},
        {"chapter": 58, "metric": "unadapted_speedup", "value": unad["speedup"], "unit": "x", "note": "Speedup vs greedy, unadapted slice, CPU"},
        {"chapter": 58, "metric": "trained_g4_accept", "value": g4["accept_rate"], "unit": "frac", "note": "Acceptance, trained 2-layer draft, gamma 4"},
        {"chapter": 58, "metric": "trained_g4_speedup", "value": g4["speedup"], "unit": "x", "note": "Speedup vs greedy, trained draft gamma 4, CPU"},
        {"chapter": 58, "metric": "trained_g4_format", "value": g4["format"], "unit": "frac", "note": "SOAP format, trained draft, honest verify"},
        {"chapter": 58, "metric": "trained_g4_match", "value": 1 if g4["match_greedy"] else 0, "unit": "bool", "note": "Token match vs greedy"},
        {"chapter": 58, "metric": "ngram_accept", "value": ng["accept_rate"], "unit": "frac", "note": "Acceptance, prompt-lookup n=2, gamma 4"},
        {"chapter": 58, "metric": "ngram_speedup", "value": ng["speedup"], "unit": "x", "note": "Speedup vs greedy, prompt-lookup, CPU"},
        {"chapter": 58, "metric": "inject_honest_format", "value": hon["format"], "unit": "frac", "note": "SOAP format, honest speculative verify"},
        {"chapter": 58, "metric": "inject_acceptall_format", "value": accall["format"], "unit": "frac", "note": "SOAP format after accepting every draft token"},
        {"chapter": 58, "metric": "inject_reserved_bytes", "value": hon["reserved_bytes"], "unit": "bytes", "note": "Reserved KV pool, honest and accept-all"},
        {"chapter": 58, "metric": "shared_prefix_tokens", "value": ident["shared_prefix"], "unit": "tok", "note": "Common chat-template prefix on the 16 notes"},
        {"chapter": 58, "metric": "export_raw_kv_bytes", "value": export["raw_kv_bytes"], "unit": "bytes", "note": "Raw KV snapshot after one prefill"},
        {"chapter": 58, "metric": "export_envelope_s", "value": export["envelope_transfer_s"], "unit": "s", "note": "10 Gbps envelope for that snapshot, not a NIC measurement"},
        {"chapter": 58, "metric": "offload_reserved_bytes", "value": off["reserved_bytes"], "unit": "bytes", "note": "Reserved fp32 pool copied as a teaching offload"},
        {"chapter": 58, "metric": "prefix_saved_frac", "value": share["saved_frac"], "unit": "frac", "note": "KV bytes saved by sharing the 46-token prefix across 16 notes"},
    ]
    # concurrency tokens at 1 and max
    rows.append({"chapter": 58, "metric": "conc1_tokens_per_s", "value": conc[0]["tokens_per_s"], "unit": "tok/s", "note": "Burst throughput at concurrency 1, CPU"})
    rows.append({"chapter": 58, "metric": "conc_max_tokens_per_s", "value": conc[-1]["tokens_per_s"], "unit": "tok/s", "note": f"Burst throughput at concurrency {conc[-1]['concurrency']}, CPU"})

    (ROOT / "ch58" / "score_rows.json").write_text(json.dumps(rows, indent=1) + "\n")

    fig_info = []
    for p in sorted(FIGDIR.glob("*.png")):
        im = Image.open(p)
        a = im.size[0] / im.size[1]
        fig_info.append((p.name, im.size[0], im.size[1], a))
        P(f"== fig {p.name} {im.size[0]}x{im.size[1]} aspect {a:.3f}")

    P(f"== report rows {len(rows)} figures {len(fig_info)}")
    (ROOT / "ch58" / "OUTPUT.txt").write_text("\n".join(out) + "\n")
    print(f"REPORT_OK {len(rows)}")


if __name__ == "__main__":
    main()
