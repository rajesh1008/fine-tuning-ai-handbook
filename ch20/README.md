# Chapter 20: Memory, precision and scale

The lab measures where training memory goes on Juno Scribe (EleutherAI/pythia-14m,
the same 60-step recipe as Chapters 16–19), checks the calculator in
`kiln.train.memory_budget` against those measurements, compares fp32, bf16 and
a simulated fp8 storage bill, and runs real multi-process DDP and FSDP on the
CPU with the gloo backend. The box has no CUDA GPU. DeepSpeed is not installed;
`configs/deepspeed/zero3.json` is the stage-3 config a reader would pass to a
GPU run, and the ZeRO bills in the lab come from the calculator.

| Script | What it does |
|---|---|
| `measure_memory.py` | Weights, gradients, AdamW state and saved activations, with and without gradient checkpointing |
| `precision.py` | fp32 / bf16 / bf16+fp32-master bills, e4m3fn round-trip, 60-step fp32 and bf16 trains |
| `fsdp_scribe.py` | 1-process vs 2-process DDP/FSDP loss match on Pythia-14M; tokens/s vs process count on a tiny decoder and on 14M |
| `inject.py` | Failure: checkpoint only `embed_in`, then trust a budget that assumed every block was checkpointed |
| `try_its.py` | Sequence-length sweep, chunked cross-entropy, ZeRO table, labelled cost estimates |
| `report.py` | Tables, figures, scoreboard rows |

The tokens-per-second plot is CPU process scaling measured here, not GPU
throughput. GPU rates that appear in the cost section are cited from a published
source and labelled as such. Run `./run_all.sh` from this folder's parent. Each
run is cached in `results.json`; delete a key to rerun it. No API key is required.
