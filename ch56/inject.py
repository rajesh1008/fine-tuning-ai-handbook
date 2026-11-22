"""Deliberate failure: invert the attention mask at run time on the same ONNX file."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ch56.common as C
from kiln.onnx import LogitsWrapper

FP32 = C.FP32_ONNX


def main():
    C.cached("inject-delta", _inject)


def _inject(log):
    model, tok = C.load_merged_scribe()
    rows = C.eval_rows()
    batches = C.ppl_batches(tok, rows)
    ids, mask = C.probe_batch(tok)
    wrap = LogitsWrapper(model).eval()
    with torch.no_grad():
        ref = wrap(ids, mask).float()
    C.drop(model, wrap)
    honest = C.OrtEngine(FP32, level="ALL", invert_mask=False)
    broken = C.OrtEngine(FP32, level="ALL", invert_mask=True)
    hon = C.grade_engine(honest, tok, rows, log, "inject-honest", batches, ref, ids, mask)
    bro = C.grade_engine(broken, tok, rows, log, "inject-broken", batches, ref, ids, mask)
    size = FP32.stat().st_size
    log(f"inject-delta  bytes_ok {size}  bytes_broken {size}  "
        f"format_ok {hon['format']}  format_broken {bro['format']}  "
        f"ppl_ok {hon['ppl']:.4f}  ppl_broken {bro['ppl']:.4f}  "
        f"all_ok {hon['all']}  all_broken {bro['all']}")
    C.drop(honest, broken)
    return {"honest": hon, "broken": bro, "bytes": size}


if __name__ == "__main__":
    main()
