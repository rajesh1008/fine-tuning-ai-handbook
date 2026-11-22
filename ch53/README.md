# Chapter 53: Numbers, precision and quantisation

The lab implements floating-point storage formats (fp16, bf16, FP8, MXFP4,
NVFP4), integer maps (scale, zero-point, group size), an LLM.int8()-style
mixed matmul, GPTQ and AWQ from scratch, SmoothQuant, a ggml Q4_0 block, and
a BitNet ternary layer in Python. Every method is measured on the Chapter 24
Juno Scribe LoRA, merged to dense fp32, using teacher-forced perplexity and
the SOAP format / all-fields grades. The box has no CUDA GPU; compute stays
in fp32 after a dequant, so the numbers are about storage formats and
reconstruction error, not vendor tensor-core kernels.

| Script | What it does |
|---|---|
| `formats.py` | FP round-trips on tensors, a parameter bill, and Scribe PPL under each format |
| `integer.py` | Absmax, zero-point, per-channel and group-size maps, including the flipped zero-point |
| `int8_llm.py` | Weight-only INT8 on Scribe, and mixed vs naive INT8 matmuls on real activations |
| `gptq_awq.py` | A single-layer GPTQ / AWQ check, then both methods on the Scribe body |
| `smooth_flex.py` | SmoothQuant W8A8, a FlexGen-style envelope, and a memmap offload timing |
| `bitnet_layer.py` | A ternary `BitLinear` trained inside a tiny Wren, versus a post-hoc snap |
| `zoo.py` | The format zoo: bits, storage, PPL, logit gap and Scribe grades |
| `inject.py` | Failure injection: asymmetric INT4 with the zero-point added, not subtracted |
| `try_its.py` | Quantising the head, a second quantisation pass, and group size 16 |
| `report.py` | Figures in `figures/ch53/` and `score_rows.json` |

The reusable kernels live in `kiln/quant/`. Run `./run_all.sh` from this
folder's parent. Each run is cached in `results.json`; delete a key to rerun
it. No API key is required.
