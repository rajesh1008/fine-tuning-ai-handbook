# Chapter 22: The adapter as an artefact

The lab trains the same Juno Scribe recipe used since Chapter 15 (EleutherAI/pythia-14m,
LoRA or QLoRA at rank 16, learning rate 3e-3) for 16 short CPU steps, then treats
the trained adapter as a versioned product: a package with hashes, a local-hub
round trip, a merge with a parity test, a model card, and two injected failures
(a missing chat template, and a wrong base revision).

| Script | What it does |
|---|---|
| `train_package.py` | Train LoRA and QLoRA, write `artifacts/juno-scribe-*-r16/` |
| `roundtrip.py` | Push and pull through `local_hub/`, then merge and compare |
| `parity.py` | Unmerged vs dense-merged LoRA; QLoRA dense vs requantised merge |
| `card.py` | Write a model card and refresh the manifest |
| `inject.py` | Missing chat template; adapter loaded on a noised base |
| `try_its.py` | Tampered weights, a refused Hub push, an honest verify |
| `report.py` | Tables, figures, scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in `results.json`;
delete a key to rerun it. No API key is required. The lab does **not** push to
the real Hugging Face Hub; `push_to_hub` is guarded by `KILN_PUSH_HUB` and is
never set here.
