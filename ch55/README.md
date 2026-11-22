# Chapter 55 lab

Prune the Chapter 24 Juno Scribe (merged) with magnitude, Wanda and a teaching
SparseGPT pass, compare 2:4 and structured width/depth/head prunes, recover a
structured prune with a short masked distillation, and run a lottery-ticket
experiment on Wren. The deliberate failure inverts Wanda scores at the same
30% sparsity.

```
bash run_all.sh
```

Scripts follow `ORDER`. Results are cached in `results.json`; delete a key to
rerun that block. The lab reuses `ch54/merged_fp32.pt` (falling back to the
Chapter 53 cache) and does not write a new 54 MB checkpoint. No API key is
required.
