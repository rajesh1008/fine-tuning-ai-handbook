"""ONNX Runtime session, copy I/O and I/O-binding helpers."""
import time
import onnxruntime as ort

LEVELS = {
    "DISABLE": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "EXTENDED": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def make_session(path, level="ALL", threads=2, providers=None, optimized_path=None, enable_profiling=False):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = LEVELS[level] if isinstance(level, str) else level
    if optimized_path:
        so.optimized_model_filepath = str(optimized_path)
    if enable_profiling:
        so.enable_profiling = True
    prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), so, providers=prov)
    return sess


def run_copy(session, input_ids, attention_mask):
    return session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0]


# [listing: io-bind]
def run_with_io_binding(session, input_ids, attention_mask):
    """Bind host buffers and run, then copy logits back to CPU."""
    io = session.io_binding()
    io.bind_cpu_input("input_ids", input_ids)
    io.bind_cpu_input("attention_mask", attention_mask)
    io.bind_output("logits")
    session.run_with_iobinding(io)
    return io.copy_outputs_to_cpu()[0]
# [/listing]


def time_runs(fn, warmup=5, repeats=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"mean": sum(ts) / len(ts), "min": min(ts), "max": max(ts), "n": len(ts)}
