# Chapter 15: Supervised fine-tuning in practice

Juno Scribe turns a vet's spoken-style dictation into a four-line SOAP record. This lab fine-tunes
EleutherAI/pythia-14m on it with TRL's `SFTTrainer` (via `kiln.train.sft`) on two CPU threads.

| Script | What it does |
|---|---|
| `base_eval.py` | scores the untrained model; prints the graded tokens of one example |
| `scribe_sft.py` | full fine-tuning with a learning curve, top-2-block freezing, LoRA r=16, 64-example run |
| `inject.py` | failure injection: completions without their end-of-sequence token |
| `try_its.py` | learning rate 5e-5; loss on the whole sequence |
| `frontier.py` | 3-shot prompt to a hosted model (xAI if `XAI_API_KEY` is set, else local ollama); cached |
| `report.py` | comparison table, figures, scoreboard rows |

Run `./run_all.sh` from this folder's parent. Each run is cached in `results.json`; delete a key to rerun it.
Hosted-model replies are cached in `frontier_cache.json`, so no key is needed to reproduce the numbers.
The key, if you use one, is read from the environment only.
