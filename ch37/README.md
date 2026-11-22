# Chapter 37: Domain adaptation

The lab pre-trains a 771,200-parameter Wren on a short general-English corpus,
then continues pre-training it on Juniper house language. A mixture sweep
varies the fraction of replayed general text. Mid-training adds a handbook-style
stream. Domain SFT is run on the base, on a mixed CPT start, and on the
mid-trained start. A deliberate failure trains on a contaminated scrape whose
house codes are inverted and whose client identifiers were not stripped.

`kiln/train/mixture.py` is the reusable core (scheduled weights and mixed
batches). The trainers live in `common.py`.

| Script | What it does |
|---|---|
| `continued_pretrain.py` | General pre-train, then 100% domain CPT |
| `mixture_sweep.py` | Domain fractions 1.00, 0.90, 0.70, 0.50, 0.25 |
| `mid_sft.py` | Handbook mid-training, an annealed mix, and four SFT starts |
| `inject.py` | Garbage corpus: inverted codes and leftover PII |
| `pii_check.py` | Reload the garbage checkpoint and print identifier completions |
| `try_its.py` | No LR re-warmup, formal vs informal style, self-continuations |
| `hosted_probe.py` | Cached Grok (or local) house-language and style probes |
| `report.py` | Figures in `figures/ch37/` and scoreboard rows |

The box has no CUDA GPU. Every number in the chapter comes from `OUTPUT.txt`.
Run `./run_all.sh` from this folder's parent. Each run is cached in
`results.json`; delete a key to rerun it. Checkpoints are written under
`artifacts/` and are gitignored (`*.pt`).

A hosted probe (xAI, model `grok-4.20-0309-non-reasoning`) answers Juniper
house questions and judges style when `XAI_API_KEY` is set. The key is read
from the environment only, never printed or written. Answers are cached in
`cache_grok.json`, so a reader without a key can replay the same numbers from
the cache, or fall back to a local stub for any uncached call.
