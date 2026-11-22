# Chapter 72 — The frontier: what comes next

A ScaleRL-style sigmoid is fitted to Wren's validation process as the step budget grows, and is compared with an unbounded linear forecast fitted on the same early window. Training is a short supervised fine-tune of `wren_ch32_cot` on CPU. Compute on the x-axis is the step count, not a GPU-hour bill. The named injection is the linear forecast, which can cross 1.0 and misses saturation on the held-out later budgets.

```bash
bash run_all.sh
```

Hosted agents and 100,000 GPU-hour ScaleRL runs are not part of this lab. Paper numbers in the chapter are labelled as such.
