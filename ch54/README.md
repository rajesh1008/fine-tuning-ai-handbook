# Chapter 54 lab

Merge the Chapter 24 Juno Scribe LoRA, convert the dense model to a teaching
container, quantise with K-quants (optionally with an importance matrix),
compare a short 4-bit QAT to a post-hoc snap, and refuse a quantise-then-convert
pipeline.

```
bash run_all.sh
```

Scripts follow `ORDER`. Results are cached in `results.json`; delete a key to
rerun that block. The merged fp32 state dict is written to `merged_fp32.pt` and
is gitignored. No API key is required.

`gguf_pipeline.sh` calls `gguf_convert.py` and will mention `llama-quantize` if
it is on PATH, but it does not invent a llama.cpp run. The teaching container
uses the magic `KGGF` so a GGUF loader will refuse it rather than misread a
layout that is not byte-identical to llama.cpp.
