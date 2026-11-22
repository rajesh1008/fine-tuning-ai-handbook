# Chapter 56 lab

Export the Chapter 24 Juno Scribe (dense-merged, reused from Chapter 54) to
ONNX, run it on ONNX Runtime's CPU execution provider, compare graph
optimisation levels and I/O binding, apply a teaching 8-bit dynamic
quantisation, and turn an ORT profile into an operator breakdown. The
deliberate failure inverts the attention mask at run time on the same ONNX
file.

This box has no CUDA GPU. Sessions are pinned to `CPUExecutionProvider`.
Large `.onnx` graphs live in `artifacts/` and are not committed.

```
bash run_all.sh
```

Requires `onnx` and `onnxruntime` in `code/.venv`. Scripts follow `ORDER`.
Results are cached in `results.json`; delete a key to rerun that block. The
lab reuses `ch54/merged_fp32.pt` (falling back to the Chapter 53 cache) and
does not write a new 54 MB PyTorch checkpoint. No API key is required.
