"""Grade the teaching engine, time KV vs no-KV, and sweep latency against batch size."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch57.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv, generate_no_kv
from kiln.train import sft

def main():
    model, tok = load_merged_scribe()
    rows = eval_rows()
    engine = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=1024)

    def grade_pt(log):
        s, outs = c55.evaluate_scribe(model, tok, rows, log)
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s.get("mean_new_tokens", s.get("mean_new"))}

    pt = cached("grade-pt", grade_pt)
    print("PT_DONE", pt)

    def grade_kv(log):
        outs = []
        stats = []
        t0 = time.perf_counter()
        for e in rows:
            ids = prompt_ids(tok, e)
            new_ids, stopped, st = generate_kv(engine, ids, max_new=MAX_NEW)
            text, n, stopped = decode_out(tok, new_ids, stopped)
            outs.append((text, n, stopped))
            stats.append(st)
        total = time.perf_counter() - t0
        s = grade_outs(outs, rows)
        mean_ttft = sum(x["ttft_s"] for x in stats) / len(stats)
        mean_pre = sum(x["prefill_ms"] for x in stats) / len(stats)
        mean_dec = sum(x["decode_ms_mean"] for x in stats) / len(stats)
        log(f"kv format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} total_s {total:.2f} mean_ttft {mean_ttft:.4f} "
            f"mean_prefill_ms {mean_pre:.2f} mean_decode_ms {mean_dec:.2f} "
            f"n {len(rows)}")
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s["mean_new"], "total_s": total, "mean_ttft_s": mean_ttft,
                "mean_prefill_ms": mean_pre, "mean_decode_ms": mean_dec, "n": len(rows)}

    kv = cached("grade-kv", grade_kv)
    print("KV_DONE", kv)

    def grade_nokv_sample(log):
        # Full 64 no-KV would be slow; time a 16-note sample and also grade those 16.
        sample = rows[:16]
        outs, stats = [], []
        t0 = time.perf_counter()
        for e in sample:
            ids = prompt_ids(tok, e)
            new_ids, stopped, st = generate_no_kv(model, tok, ids, max_new=MAX_NEW)
            text, n, stopped = decode_out(tok, new_ids, stopped)
            outs.append((text, n, stopped))
            stats.append(st)
        total = time.perf_counter() - t0
        s = grade_outs(outs, sample)
        mean_ttft = sum(x["ttft_s"] for x in stats) / len(stats)
        mean_pre = sum(x["prefill_ms"] for x in stats) / len(stats)
        mean_dec = sum(x["decode_ms_mean"] for x in stats) / len(stats)
        log(f"nokv16 format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} total_s {total:.2f} mean_ttft {mean_ttft:.4f} "
            f"mean_prefill_ms {mean_pre:.2f} mean_decode_ms {mean_dec:.2f} n 16")
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s["mean_new"], "total_s": total, "mean_ttft_s": mean_ttft,
                "mean_prefill_ms": mean_pre, "mean_decode_ms": mean_dec, "n": 16}

    nokv = cached("grade-nokv-16", grade_nokv_sample)
    print("NOKV_DONE", nokv)

    def kv_sample16(log):
        sample = rows[:16]
        outs, stats = [], []
        t0 = time.perf_counter()
        for e in sample:
            ids = prompt_ids(tok, e)
            new_ids, stopped, st = generate_kv(engine, ids, max_new=MAX_NEW)
            text, n, stopped = decode_out(tok, new_ids, stopped)
            outs.append((text, n, stopped))
            stats.append(st)
        total = time.perf_counter() - t0
        s = grade_outs(outs, sample)
        log(f"kv16 format {s['format']} all {s['all']} stopped {s['stopped']} "
            f"mean_new {s['mean_new']} total_s {total:.2f} "
            f"mean_ttft {sum(x['ttft_s'] for x in stats)/16:.4f} "
            f"mean_prefill_ms {sum(x['prefill_ms'] for x in stats)/16:.2f} "
            f"mean_decode_ms {sum(x['decode_ms_mean'] for x in stats)/16:.2f} n 16")
        return {"format": s["format"], "all": s["all"], "stopped": s["stopped"],
                "mean_new": s["mean_new"], "total_s": total,
                "mean_ttft_s": sum(x["ttft_s"] for x in stats) / 16,
                "mean_prefill_ms": sum(x["prefill_ms"] for x in stats) / 16,
                "mean_decode_ms": sum(x["decode_ms_mean"] for x in stats) / 16, "n": 16}

    kv16 = cached("grade-kv-16", kv_sample16)
    print("KV16_DONE", kv16)

    def sweep_batch(log):
        # Fixed first 8 notes, cycle if batch > 8. Measure static engine batch decode
        # by running generate on B prompts together via run_static arrival_s=0.
        from serve.scratch_server.scheduler import run_static, summarise
        base = [prompt_ids(tok, e) for e in rows[:8]]
        out = []
        for B in (1, 2, 4, 8):
            prompts = (base * ((B + 7) // 8))[:B]
            # fresh engine pages
            eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=2048)
            done, makespan = run_static(eng, prompts, max_new=MAX_NEW, batch_size=B, arrival_s=0.0)
            sm = summarise(done, makespan, tok.eos_token_id)
            rec = {"batch": B, "makespan_s": sm["makespan_s"], "mean_latency_s": sm["mean_latency_s"],
                   "mean_ttft_s": sm["mean_ttft_s"], "notes_per_s": sm["notes_per_s"],
                   "tokens_per_s": sm["tokens_per_s"], "mean_new": sm["mean_new"]}
            log(f"batch {B} makespan {sm['makespan_s']:.3f}s mean_lat {sm['mean_latency_s']:.3f}s "
                f"ttft {sm['mean_ttft_s']:.3f}s notes_s {sm['notes_per_s']:.3f} "
                f"tok_s {sm['tokens_per_s']:.2f} mean_new {sm['mean_new']:.1f}")
            out.append(rec)
        return out

    sweep = cached("latency-vs-batch", sweep_batch)
    print("SWEEP_DONE", sweep)

    def kv_bytes(log):
        b = kv_bytes_per_token()
        log(f"kv_bytes_per_token {b} layers {N_LAYERS} heads {N_HEADS} head_dim {HEAD_DIM}")
        log(f"block_bytes {engine.pool.block_bytes()} block_size {BLOCK_SIZE}")
        return {"kv_bytes_per_token": b, "block_bytes": engine.pool.block_bytes(),
                "block_size": BLOCK_SIZE, "n_blocks_default": 1024}

    cached("kv-footprint", kv_bytes)
    drop(model, engine)

if __name__ == "__main__":
    main()
