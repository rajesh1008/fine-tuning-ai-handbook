# Chapter 16: Hyperparameters and the training loop

The lab fine-tunes EleutherAI/pythia-14m on Juno Scribe, the same task as Chapter 15,
while changing one training choice at a time: the peak learning rate, the schedule,
gradient-accumulation normalisation, the optimiser, LoRA's learning rate, the seed,
and the early-stopping rule.

| Script | What it does |
|---|---|
| `lr_sweep.py` | five peak learning rates under a cosine schedule with a 6-step warm-up |
| `schedules.py` | cosine, linear and constant, with and without warm-up, at 1e-3 |
| `accum_bug.py` | a token-level arithmetic demo, then token-weighted accumulation against a single large batch, an unscaled accumulation, and a micro-batch-mean scale |
| `optimizers.py` | optimiser-state memory, then 8-bit AdamW and Muon against AdamW |
| `callbacks.py` | prints the hook order of one step, then early stopping on held-out all-fields with patience 2 |
| `inject.py` | failure injection: stop when the training loss falls below 0.30 |
| `try_its.py` | LoRA at 1e-3, 3e-3 and 1e-2; weight decay 0.1; a repeated seed-0 run and a seed-1 run |
| `report.py` | comparison table, figures, scoreboard rows |

Run `./run_all.sh` from this folder's parent. Each run is cached in `results.json`; delete a key to rerun it.
The training loop lives in `kiln/train/hparams.py`. No API key is required.
