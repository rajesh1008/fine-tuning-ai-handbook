# Chapter 17: What fine-tuning changes

The lab fine-tunes EleutherAI/pythia-14m on Juno Scribe, the same task as
Chapters 15 and 16, and then measures what moved: per-layer weight deltas,
a held-out forgetting battery, KL from the base model, a new-facts
hallucination probe, and an on-policy comparison (RL's Razor).

| Script | What it does |
|---|---|
| `delta_norms.py` | base-model battery, then a 60-step full SFT with snapshots of deltas, KL and forgetting |
| `variants.py` | LoRA rank 16 and a top-two-block freeze, for the layer and plasticity comparisons |
| `hallucinate.py` | known-ish vs unknown Juniper facts, fit rates, and a marker-intrusion probe |
| `razor.py` | a 16-step gold seed, then gold SFT against on-policy REINFORCE for 44 more steps |
| `inject.py` | failure injection: replay scored on the same eight sentences it trained on |
| `try_its.py` | honest replay mixed into Scribe SFT; a second-task SFT with no replay |
| `report.py` | comparison tables, figures, scoreboard rows |

The battery itself lives in `kiln/eval/forgetting_battery.py`. Run `./run_all.sh`
from this folder's parent. Each run is cached in `results.json`; delete a key to
rerun it. No API key is required.
