"""Export the merged Scribe to ONNX, inspect the graph, compare runtimes, quantise."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ch56.common as C
from kiln.onnx import LogitsWrapper, export_logits, inspect_graph, make_session, run_copy, run_with_io_binding, time_runs

ART = C.ART
FP32 = C.FP32_ONNX
INT8 = C.INT8_ONNX


def _serialise_ops(ops):
    return dict(sorted(ops.items(), key=lambda kv: (-kv[1], kv[0])))


def main():
    C.cached("export-fp32", _export)
    C.cached("inspect-fp32", _inspect)
    C.cached("parity-pt-ort", _parity)
    C.cached("opt-levels", _opt_levels)
    C.cached("io-binding", _io_binding)
    C.cached("quant-int8", _quant_int8)
    C.cached("grade-pt", _grade_pt)
    C.cached("grade-ort-all", _grade_ort_all)
    C.cached("grade-ort-disable", _grade_ort_disable)
    C.cached("grade-int8", _grade_int8)


def _export(log):
    model, tok = C.load_merged_scribe()
    wrap = LogitsWrapper(model).eval()
    ids = torch.randint(0, 1000, (1, 16), dtype=torch.long)
    mask = torch.ones_like(ids)
    t0 = time.time()
    with torch.no_grad():
        export_logits(wrap, FP32, ids, mask, opset=17)
    dt = time.time() - t0
    size = FP32.stat().st_size
    log(f"exported {FP32}  bytes {size}  export_s {dt:.2f}  opset 17")
    C.drop(model, wrap)
    return {"path": str(FP32), "bytes": size, "export_s": dt, "opset": 17}


def _inspect(log):
    m = onnx.load(str(FP32), load_external_data=True)
    onnx.checker.check_model(m)
    info = inspect_graph(m)
    info["bytes"] = FP32.stat().st_size
    top = list(_serialise_ops(info["ops"]).items())[:12]
    log(f"ir {info['ir_version']}  opset {info['opset']}  nodes {info['nodes']}  "
        f"initializers {info['initializers']}  op_types {info['op_types']}  bytes {info['bytes']}")
    log("top ops  " + "  ".join(f"{k} {v}" for k, v in top))
    log("checker ok")
    info["ops"] = _serialise_ops(info["ops"])
    return info


def _parity(log):
    model, tok = C.load_merged_scribe()
    wrap = LogitsWrapper(model).eval()
    ids, mask = C.probe_batch(tok)
    with torch.no_grad():
        ref = wrap(ids, mask).float()
    sess = make_session(FP32, level="ALL", threads=C.THREADS)
    got = torch.from_numpy(run_copy(sess, ids.numpy(), mask.numpy())).float()
    t = min(ref.shape[1], got.shape[1])
    a, b = ref[:, :t], got[:, :t]
    gap = float((a - b).abs().max())
    rmse = float(torch.sqrt(((a - b) ** 2).mean()))
    argmax = float((a.argmax(-1) == b.argmax(-1)).float().mean())
    log(f"parity ALL  logit_max {gap:.6f}  logit_rmse {rmse:.6f}  argmax {argmax:.4f}  "
        f"shape {tuple(a.shape)}  providers {sess.get_providers()}")
    C.drop(model, wrap, sess)
    return {"logit_max": gap, "logit_rmse": rmse, "argmax": argmax,
            "shape": list(a.shape), "providers": ["CPUExecutionProvider"]}


def _opt_levels(log):
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 1000, size=(1, 64), dtype=np.int64)
    mask = np.ones_like(ids)
    rows = []
    for name in ("DISABLE", "BASIC", "EXTENDED", "ALL"):
        dump = ART / f"scribe_opt_{name}.onnx"
        if dump.exists():
            dump.unlink()
        sess = make_session(FP32, level=name, threads=C.THREADS, optimized_path=dump)
        stats = time_runs(lambda: run_copy(sess, ids, mask), warmup=8, repeats=25)
        if dump.exists() and dump.stat().st_size > 0:
            info = inspect_graph(onnx.load(str(dump), load_external_data=True))
            nodes, ops, size = info["nodes"], info["ops"], dump.stat().st_size
            if name != "ALL":
                dump.unlink()
        else:
            info = inspect_graph(onnx.load(str(FP32), load_external_data=True))
            nodes, ops, size = info["nodes"], info["ops"], FP32.stat().st_size
        interest = {k: ops.get(k, 0) for k in
                    ("MatMul", "FusedMatMul", "Add", "BiasGelu", "LayerNormalization",
                     "SkipLayerNormalization", "Attention", "Gelu")}
        log(f"opt {name}  mean_s {stats['mean']:.5f}  min_s {stats['min']:.5f}  "
            f"nodes {nodes}  bytes {size}  interest {interest}")
        rows.append({"level": name, "mean_s": stats["mean"], "min_s": stats["min"],
                     "max_s": stats["max"], "n": stats["n"], "nodes": nodes,
                     "bytes": size, "interest": interest, "ops": _serialise_ops(ops)})
        C.drop(sess)
    return {"seq": 64, "batch": 1, "rows": rows}


def _io_binding(log):
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 1000, size=(1, 64), dtype=np.int64)
    mask = np.ones_like(ids)
    sess = make_session(FP32, level="ALL", threads=C.THREADS)
    copy = time_runs(lambda: run_copy(sess, ids, mask), warmup=8, repeats=30)
    bind = time_runs(lambda: run_with_io_binding(sess, ids, mask), warmup=8, repeats=30)
    a = run_copy(sess, ids, mask)
    b = run_with_io_binding(sess, ids, mask)
    gap = float(np.max(np.abs(a - b)))
    log(f"copy  mean_s {copy['mean']:.5f}  min_s {copy['min']:.5f}")
    log(f"io_bind  mean_s {bind['mean']:.5f}  min_s {bind['min']:.5f}  "
        f"ratio_copy_over_bind {copy['mean'] / max(bind['mean'], 1e-9):.3f}  logit_max {gap:.6f}")
    C.drop(sess)
    return {"copy": copy, "io_bind": bind, "logit_max": gap, "seq": 64}


def _quant_int8(log):
    t0 = time.time()
    quantize_dynamic(str(FP32), str(INT8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    dt = time.time() - t0
    info = inspect_graph(onnx.load(str(INT8), load_external_data=True))
    log(f"int8 MatMul/Gemm QInt8  bytes {INT8.stat().st_size}  quant_s {dt:.2f}  "
        f"nodes {info['nodes']}  op_types {info['op_types']}")
    qops = {k: info["ops"].get(k, 0) for k in
            ("MatMul", "MatMulInteger", "DynamicQuantizeLinear", "QLinearMatMul", "Cast")}
    log("int8 ops of interest  " + "  ".join(f"{k} {v}" for k, v in qops.items()))
    info["bytes"] = INT8.stat().st_size
    info["quant_s"] = dt
    info["ops"] = _serialise_ops(info["ops"])
    return info


def _prepare_grades():
    model, tok = C.load_merged_scribe()
    rows = C.eval_rows()
    batches = C.ppl_batches(tok, rows)
    ids, mask = C.probe_batch(tok)
    wrap = LogitsWrapper(model).eval()
    with torch.no_grad():
        ref = wrap(ids, mask).float()
    return model, tok, rows, batches, ids, mask, ref, wrap


def _grade_pt(log):
    model, tok, rows, batches, ids, mask, ref, wrap = _prepare_grades()
    g, _ = C.c53.evaluate_scribe(model, tok, rows, log)
    ppl, ntok = C.c53.perplexity(model, batches)
    log(f"pt  format {g['format']}  all {g['all']}  stopped {g['stopped']}  "
        f"mean_new_tokens {g['mean_new_tokens']}  ppl {ppl:.4f}  tokens {ntok}")
    C.drop(model, wrap)
    return {"format": g["format"], "all": g["all"], "stopped": g["stopped"],
            "S": g.get("S"), "O": g.get("O"), "A": g.get("A"), "P": g.get("P"),
            "mean_new_tokens": g["mean_new_tokens"], "ppl": ppl, "tokens": ntok}


def _grade_one(path, level, log, label):
    model, tok, rows, batches, ids, mask, ref, wrap = _prepare_grades()
    C.drop(model, wrap)
    eng = C.OrtEngine(path, level=level)
    row = C.grade_engine(eng, tok, rows, log, label, batches, ref, ids, mask)
    C.drop(eng)
    return row


def _grade_ort_all(log):
    return _grade_one(FP32, "ALL", log, "ort-all")


def _grade_ort_disable(log):
    return _grade_one(FP32, "DISABLE", log, "ort-disable")


def _grade_int8(log):
    return _grade_one(INT8, "ALL", log, "ort-int8")


if __name__ == "__main__":
    main()
