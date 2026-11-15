# The Fine-Tuning and Post-Training AI Handbook: companion code

Companion code for *The Fine-Tuning and Post-Training AI Handbook* by Rajesh Ranjan Mahapatra. MIT licence.

Every listing in the book is cut from these files between `# [listing: NAME]` and `# [/listing]` markers, and every printed number in the book is copied from a chapter's `OUTPUT.txt`, produced by running that chapter's `run_all.sh`.

## Layout

- `kiln/`: the shared package: the synthetic Juniper Veterinary Partners data generator (`juniper.py`), the scoreboard, Wren (a tiny decoder-only transformer, `wren.py`), byte-level BPE (`bpe.py`), a scalar autograd engine, the VRAM calculator (`vram.py`), text utilities and plotting style. From Chapter 12, `kiln/eval/` holds the evaluation harness: scorers and intervals (`metrics.py`), runs and per-item records (`harness.py`) and release gates (`gates.py`).
- `data/`: deterministic fixtures (triage train/dev/test splits, a synthetic formulary; all doses are synthetic and must not be used clinically), dated model-card snapshots, and `jvb_v1.json`, the Juniper Vet Bench built by `ch12/build_jvb.py` (frozen and canaried: never add it to training data).
- `chNN/`: one folder per chapter, with `run_all.sh`, the scripts it runs (listed in `ORDER`), `lab.py`, `inject.py` (the failure injection), `try_its.py` and the committed `OUTPUT.txt`.
- `setup/`: `Dockerfile`, `environment.yml` and `download_models.py`.

## Quick start (CPU)

```bash
uv venv && uv pip install -e .        # or: conda env create -f setup/environment.yml
python setup/download_models.py       # once, online: Qwen2.5-0.5B/1.5B-Instruct and the GPT-2 tokenizer
./ch08/run_all.sh                     # environment check and memory calculator
./run_all.sh                          # every chapter
```

Part I (chapters 1–8) runs on a laptop CPU; the book's outputs were produced on an 8-core x86 machine with 16 GB RAM, PyTorch 2.15 (CPU), Transformers 5.22, PEFT 0.21 and TRL 1.18.

## Secrets

Labs that call a hosted model read API keys from environment variables (for example `ANTHROPIC_API_KEY`). Keys are never written into code, printed, logged or committed. No Part I lab needs a key.
