"""Memory and energy envelopes: weights, KV at several contexts, resident vs reload."""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch60.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv


def memory(log):
    ctxs = (128, 512, 2048)
    kv = kv_bytes_per_token(4)
    rows = []
    fp32_w = PARAMS * 4
    int8_w = ONNX_INT8.stat().st_size if ONNX_INT8.exists() else None
    onnx_w = ONNX_FP32.stat().st_size if ONNX_FP32.exists() else None
    for ctx in ctxs:
        rec = {
            "ctx": ctx,
            "kv_bytes_fp32": kv * ctx,
            "base_plus_kv_fp32": fp32_w + kv * ctx,
            "kv_bytes_per_token": kv,
        }
        rows.append(rec)
        log(f"ctx {ctx} kv_fp32 {rec['kv_bytes_fp32']} base_plus_kv {rec['base_plus_kv_fp32']}")
    log(f"weight_fp32 {fp32_w} onnx_fp32 {onnx_w} onnx_int8 {int8_w} kv_per_token {kv}")
    return {
        "weight_fp32": fp32_w, "onnx_fp32": onnx_w, "onnx_int8": int8_w,
        "params": PARAMS, "kv_bytes_per_token_fp32": kv, "rows": rows,
        "note": "Envelope arithmetic, not an RSS of 2048-token loads.",
    }


def resident_vs_reload(log):
    """One resident model versus reloading weights for each of 4 notes."""
    rows = notes(4)
    model, tok = load_merged_scribe()
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
    rss_res = rss_bytes()
    t0, cpu0 = time.perf_counter(), cpu_seconds()
    outs = []
    for row in rows:
        ids = prompt_ids(tok, row)
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=MAX_NEW)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        outs.append((text, n_new, stopped))
    res = {
        "wall_s": round(time.perf_counter() - t0, 4),
        "cpu_s": round(cpu_seconds() - cpu0, 4),
        "rss_bytes": rss_res,
        "grade": grade_outs(outs, rows),
        "n": len(rows),
    }
    log(f"resident n {res['n']} wall_s {res['wall_s']} cpu_s {res['cpu_s']} "
        f"rss {res['rss_bytes']} format {res['grade']['format']} all {res['grade']['all']}")
    drop(eng, model)

    # Reload the merged weights for each note (cold start per request).
    walls, cpus, rsses, outs = [], [], [], []
    for row in rows:
        model, tok = load_merged_scribe()
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
        rsses.append(rss_bytes())
        t0, cpu0 = time.perf_counter(), cpu_seconds()
        ids = prompt_ids(tok, row)
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=MAX_NEW)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        walls.append(time.perf_counter() - t0)
        cpus.append(cpu_seconds() - cpu0)
        outs.append((text, n_new, stopped))
        drop(eng, model)
    rel = {
        "n": len(rows),
        "wall_s": round(sum(walls), 4),
        "mean_wall_s": round(sum(walls) / len(walls), 4),
        "cpu_s": round(sum(cpus), 4),
        "mean_rss_bytes": int(sum(rsses) / len(rsses)),
        "grade": grade_outs(outs, rows),
        "note": "Wall includes generate only after each load; load time is in cpu_s of this process.",
    }
    # Also time the loads themselves in a second pass? The load is inside the loop but
    # walls were measured after load. Record load+generate as a separate figure.
    load_walls = []
    outs2 = []
    for row in rows:
        t0 = time.perf_counter()
        model, tok = load_merged_scribe()
        eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)
        ids = prompt_ids(tok, row)
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=MAX_NEW)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        load_walls.append(time.perf_counter() - t0)
        outs2.append((text, n_new, stopped))
        drop(eng, model)
    rel["load_plus_generate_wall_s"] = round(sum(load_walls), 4)
    rel["mean_load_plus_generate_s"] = round(sum(load_walls) / len(load_walls), 4)
    rel["grade_load"] = grade_outs(outs2, rows)
    log(f"reload generate_only wall_s {rel['wall_s']} load_plus_gen {rel['load_plus_generate_wall_s']} "
        f"mean_load_plus_gen {rel['mean_load_plus_generate_s']} format {rel['grade_load']['format']}")
    return {"resident": res, "reload": rel, "n": len(rows)}


def main():
    cached("memory-envelope", memory)
    cached("resident-vs-reload", resident_vs_reload)


if __name__ == "__main__":
    main()
