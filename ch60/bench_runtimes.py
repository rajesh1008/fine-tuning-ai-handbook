"""Tokens/s, SOAP grades, RSS and a CPU-second energy envelope on this CPU."""
import time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ch60.common import *
from serve.scratch_server.engine import ScratchEngine, generate_kv
from edge.runner import parse_modelfile, apply_template, LocalRunner


def _grade_loop(log, label, rows, gen_one, rss0=None):
    outs, walls, ttfts, n_news = [], [], [], []
    cpu0, t0 = cpu_seconds(), time.perf_counter()
    for row in rows:
        rec = gen_one(row)
        outs.append((rec["text"], rec["n_new"], rec["stopped"]))
        walls.append(rec["wall_s"])
        ttfts.append((rec.get("stats") or {}).get("ttft_s") or rec["wall_s"])
        n_news.append(rec["n_new"])
    wall = time.perf_counter() - t0
    cpu = cpu_seconds() - cpu0
    s = grade_outs(outs, rows)
    new_tok = sum(n_news)
    s.update({
        "label": label, "n": len(rows), "wall_s": round(wall, 4),
        "mean_latency_s": round(sum(walls) / len(walls), 4),
        "mean_ttft_s": round(sum(ttfts) / len(ttfts), 4),
        "tokens_per_s": round(new_tok / wall, 4) if wall else None,
        "new_tokens": new_tok, "cpu_s": round(cpu, 4),
        "rss_bytes": rss_bytes(), "rss0_bytes": rss0,
        "energy": energy_envelope(cpu),
        "sample": outs[0][0][:200],
    })
    log(f"{label} format {s['format']} all {s['all']} stopped {s['stopped']} "
        f"mean_new {s['mean_new']} wall_s {s['wall_s']} tokens_per_s {s['tokens_per_s']} "
        f"mean_ttft_s {s['mean_ttft_s']} cpu_s {s['cpu_s']} rss {s['rss_bytes']} "
        f"J_at_15W {s['energy']['J_at_15W']} sample {outs[0][0][:100]!r}")
    return s


def pytorch_kv(log):
    rows = notes()
    model, tok = load_merged_scribe()
    rss0 = rss_bytes()
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)

    def gen_one(row):
        ids = prompt_ids(tok, row)
        t0 = time.perf_counter()
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=MAX_NEW)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        return {"text": text, "n_new": n_new, "stopped": stopped,
                "wall_s": time.perf_counter() - t0, "stats": stats}

    s = _grade_loop(log, "pytorch-kv", rows, gen_one, rss0=rss0)
    s["runtime"] = "pytorch-kv"
    s["weight_bytes"] = PARAMS * 4
    drop(eng, model)
    return s


def ort_run(log, path, label):
    rows = notes()
    model, tok = load_merged_scribe()  # tokenizer + template only; drop weights after
    tmpl = tok
    drop(model)
    rss0 = rss_bytes()
    engine = c56.OrtEngine(path, level="ALL", threads=THREADS)
    log(f"{label} providers {engine.providers} file_bytes {path.stat().st_size}")

    def gen_one(row):
        t0 = time.perf_counter()
        outs = engine.generate(tmpl, [scribe.messages(row, False)], max_new=MAX_NEW, bs=1)
        text, n_new, stopped = outs[0]
        return {"text": text, "n_new": n_new, "stopped": stopped,
                "wall_s": time.perf_counter() - t0, "stats": {}}

    s = _grade_loop(log, label, rows, gen_one, rss0=rss0)
    s["runtime"] = label
    s["providers"] = engine.providers
    s["weight_bytes"] = path.stat().st_size
    s["onnx_path"] = str(path)
    s["note"] = "ORT export is a full-sequence logits graph, not a paged KV decoder."
    drop(engine)
    return s


def modelfile_pytorch(log):
    """Honest teaching Modelfile on the paged engine."""
    rows = notes()
    spec = parse_modelfile(MODELFILE)
    log(f"modelfile from={spec['from']} template={spec['template']!r}")
    model, tok = load_merged_scribe()
    eng = ScratchEngine(model, tok, block_size=BLOCK_SIZE, n_blocks=N_BLOCKS)

    def _gen(ids, max_new):
        new_ids, stopped, stats = generate_kv(eng, ids, max_new=max_new)
        text, n_new, stopped = decode_out(tok, new_ids, stopped)
        return text, n_new, stopped, stats

    runner = LocalRunner(spec, _gen, tok)

    def gen_one(row):
        rec = runner.generate(row["dictation"])
        return rec

    s = _grade_loop(log, "modelfile-honest", rows, gen_one, rss0=rss_bytes())
    s["from"] = spec["from"]
    s["template"] = spec["template"]
    drop(eng, model)
    return s


def main():
    cached("pytorch-kv-16", pytorch_kv)
    if ONNX_FP32.exists():
        cached("ort-fp32-16", lambda log: ort_run(log, ONNX_FP32, "ort-fp32"))
    else:
        print("missing", ONNX_FP32)
    if ONNX_INT8.exists():
        cached("ort-int8-16", lambda log: ort_run(log, ONNX_INT8, "ort-int8"))
    else:
        print("missing", ONNX_INT8)
    cached("modelfile-honest-16", modelfile_pytorch)


if __name__ == "__main__":
    main()
