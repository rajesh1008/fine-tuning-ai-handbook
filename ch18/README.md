# Chapter 18: Low-rank adaptation from first principles

The lab implements LoRA as `kiln.peft.LoraLinear`, checks it against Hugging Face
PEFT, and fine-tunes EleutherAI/pythia-14m on Juno Scribe (the same task and the
same 60-step recipe as Chapters 16 and 17). The LoRA learning rate is $3\times10^{-3}$,
ten times the full-SFT peak, following the Chapter 16/17 window and the 2025
"LoRA Without Regret" recommendation.

| Script | What it does |
|---|---|
| `check_peft.py` | a printable 3x4 SVD, a numerical match against PEFT, the merge identity, zero-B and PiSSA init checks |
| `rank_sweep.py` | full SFT, PEFT r=16, and from-scratch LoRA at ranks 1, 2, 4, 8, 16, 32, 64 |
| `targets_ablation.py` | attention-only r=16 vs a parameter-matched attention-only r=43 |
| `scaling.py` | alpha in {8, 16, 64} and rsLoRA at two alphas |
| `variants.py` | LoRA+ (ratios 4 and 16), PiSSA, VeRA |
| `inject.py` | failure injection: B is Kaiming-initialised instead of zero |
| `try_its.py` | forgotten 1/r scaling, and LoRA at the full-SFT learning rate |
| `report.py` | comparison tables, figures, scoreboard rows |

The adapter implementation lives in `kiln/peft/lora_from_scratch.py`. Run
`./run_all.sh` from this folder's parent. Each run is cached in `results.json`;
delete a key to rerun it. No API key is required.
