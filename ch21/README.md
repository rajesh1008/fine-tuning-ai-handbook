# Chapter 21: Reading training signals and debugging runs

The lab trains the same Juno Scribe recipe as Chapters 15–20 (EleutherAI/pythia-14m,
the Chapter 16 learning rate of 3e-4, 16 short CPU steps instead of 60) under six
deliberately broken configs, then under the fix for each one. `kiln.train.monitor`
is asked to flag every broken run. A seventh script snapshots a run at step 8 and
resumes it, and checks that the losses match the uninterrupted curve.

| Script | What it does |
|---|---|
| `failure_injections/` | Six broken configs and their fixes: template mismatch, exploding accumulation, NaN, loss spike, dead adapter, label leakage |
| `checkpoint_resume.py` | Snapshot at step 8, resume to 16, compare every-step loss |
| `try_its.py` | Resume that forgot the optimiser; prompt-token loss; a monitor threshold that misses the spike |
| `report.py` | Tables, figures, scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in `results.json`;
delete a key to rerun it. No API key is required.
