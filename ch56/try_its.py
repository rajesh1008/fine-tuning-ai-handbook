"""Scripted try-its: silent CUDA fallback, default QUInt8, and a BERT-typed transformer optimiser."""
import sys, time, warnings
from pathlib import Path
import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ch56.common as C
from kiln.onnx import make_session, inspect_graph, LogitsWrapper

FP32 = C.FP32_ONNX


def main():
    C.cached("try-cuda-fallback", _cuda_fallback)
    C.cached("try-uint8-default", _uint8_default)
    C.cached("try-bert-optimizer", _bert_optimizer)


def _cuda_fallback(log):
    # Do not add AzureExecutionProvider: this build lists it, and we pin to local CPU.
    import onnxruntime as ort
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sess = make_session(FP32, level="ALL", threads=C.THREADS,
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        msgs = [str(w.message) for w in caught]
    actual = list(sess.get_providers())
    available = list(ort.get_available_providers())
    log(f"requested ['CUDAExecutionProvider', 'CPUExecutionProvider']  "
        f"actual {actual}  available {available}")
    for m in msgs:
        if "CUDA" in m or "provider" in m.lower():
            log(f"warning  {m[:240]}")
    C.drop(sess)
    return {"requested": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "actual": actual, "available": available, "warnings": [m[:240] for m in msgs]}


def _uint8_default(log):
    path = C.ART / "scribe_int8_default_uint8.onnx"
    t0 = time.time()
    quantize_dynamic(str(FP32), str(path), weight_type=QuantType.QUInt8)
    dt = time.time() - t0
    log(f"uint8-default  bytes {path.stat().st_size}  quant_s {dt:.2f}")
    model, tok = C.load_merged_scribe()
    rows = C.eval_rows()
    batches = C.ppl_batches(tok, rows)
    ids, mask = C.probe_batch(tok)
    wrap = LogitsWrapper(model).eval()
    with torch.no_grad():
        ref = wrap(ids, mask).float()
    C.drop(model, wrap)
    eng = C.OrtEngine(path, level="ALL")
    row = C.grade_engine(eng, tok, rows, log, "try-uint8-default", batches, ref, ids, mask)
    row["bytes"] = path.stat().st_size
    row["quant_s"] = dt
    C.drop(eng)
    return row


def _bert_optimizer(log):
    from onnxruntime.transformers import optimizer as tropt
    dest = C.ART / "scribe_tr_bert.onnx"
    t0 = time.time()
    opt = tropt.optimize_model(str(FP32), model_type="bert", num_heads=4, hidden_size=128)
    opt.save_model_to_file(str(dest))
    dt = time.time() - t0
    info = inspect_graph(onnx.load(str(dest), load_external_data=True))
    log(f"bert-optimizer  bytes {dest.stat().st_size}  opt_s {dt:.2f}  nodes {info['nodes']}")
    model, tok = C.load_merged_scribe()
    rows = C.eval_rows()
    batches = C.ppl_batches(tok, rows)
    ids, mask = C.probe_batch(tok)
    wrap = LogitsWrapper(model).eval()
    with torch.no_grad():
        ref = wrap(ids, mask).float()
    C.drop(model, wrap)
    eng = C.OrtEngine(dest, level="DISABLE")
    row = C.grade_engine(eng, tok, rows, log, "try-bert-optimizer", batches, ref, ids, mask)
    row["bytes"] = dest.stat().st_size
    row["nodes"] = info["nodes"]
    row["opt_s"] = dt
    C.drop(eng)
    return row


if __name__ == "__main__":
    main()
