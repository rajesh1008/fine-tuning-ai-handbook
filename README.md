# The Fine-Tuning and Post-Training AI Handbook

Companion code for *The Fine-Tuning and Post-Training AI Handbook* by **Rajesh Ranjan Mahapatra**.

The public repository for this code is intended to be [github.com/rajesh1008/fine-tuning-ai-handbook](https://github.com/rajesh1008/fine-tuning-ai-handbook). The labs are MIT-licensed (see `LICENSE`). Every listing in the book is cut from these files between `# [listing: NAME]` and `# [/listing]` markers, and every printed number is copied from a chapter's `OUTPUT.txt`, produced by running that chapter's lab script.

## The kiln toolkit

`kiln/` is the shared package the labs build on:

- **Juniper Veterinary Partners** fixtures and the synthetic data generator (`juniper.py`)
- **Wren**, a 771,200-parameter decoder-only transformer used as a CPU-friendly teaching model (`wren.py`)
- Byte-level BPE (`bpe.py`), a scalar autograd engine, the VRAM calculator (`vram.py`), text utilities and plotting style
- The evaluation harness in `kiln/eval/` (scorers, intervals, runs, release gates)
- Later chapters add PEFT, rewards, serving, quantisation, RAG, safety and cost helpers under the same package

`data/` holds deterministic fixtures (triage splits, a synthetic formulary). All doses are synthetic and must not be used clinically. `jvb_v1.json` is the Juniper Vet Bench built by `ch12/build_jvb.py`; it is frozen and canaried, and must never be added to training data.

## Quick start (CPU)

The book's official logs were produced on an 8-core x86 machine with 16 GB RAM, Python 3.13, **PyTorch 2.15** (CPU), **Transformers 5.22**, **PEFT 0.21** and **TRL 1.18**. A GPU is not required. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
# or: pip install -r requirements.txt && pip install -e .
python setup/download_models.py   # once, online: Qwen2.5-0.5B/1.5B-Instruct and the GPT-2 tokenizer
bash ch08/run_all.sh              # environment check and memory calculator
```

If you use `uv` or conda instead:

```bash
uv venv && uv pip install -e .
# or: conda env create -f setup/environment.yml
```

To rerun every chapter that ships a `run_all.sh`:

```bash
bash run_all.sh
```

Each chapter writes its own `OUTPUT.txt` at the repo root of that chapter. Deleting a key in the chapter's `results.json` (when that cache exists) is usually enough to rerun one block.

## Optional Grok calls

Labs that call a hosted model read `XAI_API_KEY` from the environment. Copy `.env.example` to `.env` and fill in a key only if you want those hosted calls. If the key is unset, the labs use a **local fallback** and still write `OUTPUT.txt`; those rows are labelled as a local fallback in the log. Keys are never printed, logged or committed. Part I does not need a key.

## Chapter labs

Unless a row says otherwise, run the lab from the repository root with `bash chNN/run_all.sh`.

### Part I. Foundations

| Folder | Lab | Run |
| --- | --- | --- |
| `ch01` | Price a dosing-style question three ways and find a break-even volume. | `bash ch01/run_all.sh` |
| `ch02` | An evaluation-gated ladder: each rung must beat the last on the same test set. | `bash ch02/run_all.sh` |
| `ch03` | What each preprocessing choice does to the best classical triage model. | `bash ch03/run_all.sh` |
| `ch04` | A one-hidden-layer triage classifier in PyTorch, with the full loop visible. | `bash ch04/run_all.sh` |
| `ch05` | Count where Wren's parameters live and what the KV cache costs. | `bash ch05/run_all.sh` |
| `ch06` | A brief fine-tune of an extended Wren, asking whether initialisation still matters. | `bash ch06/run_all.sh` |
| `ch07` | A sensitivity sweep: does a model ranking survive a change of weights? | `bash ch07/run_all.sh` |
| `ch08` | Check the memory calculator against bytes PyTorch actually allocates, on a 0.5B model (CPU). | `bash ch08/run_all.sh` |

### Part II. Data and measurement

| Folder | Lab | Run |
| --- | --- | --- |
| `ch09` | A raw practice export cleaned, de-duplicated, redacted, decontaminated and versioned. | `bash ch09/run_all.sh` |
| `ch10` | Dosing reasoning traces from a teacher, verified against the formulary. | `bash ch10/run_all.sh` |
| `ch11` | Chat templates, loss masks and packing on Juniper messaging conversations. | `bash ch11/run_all.sh` |
| `ch12` | Build the Juniper Vet Bench and the evaluation yardstick. | `bash ch12/run_all.sh` |
| `ch13` | Judges, humans and benchmarks on that yardstick. | `bash ch13/run_all.sh` |

### Part III. Supervised fine-tuning and parameter efficiency

| Folder | Lab | Run |
| --- | --- | --- |
| `ch14` | A speed run: supervised fine-tuning and RL from scratch on Wren. | `bash ch14/run_all.sh` |
| `ch15` | Supervised fine-tuning of Juno Scribe (a SOAP note writer) in practice. | `bash ch15/run_all.sh` |
| `ch16` | Hyperparameters and the training loop on the same Scribe task (Pythia-14M). | `bash ch16/run_all.sh` |
| `ch17` | What fine-tuning changes, including a forgetting battery. | `bash ch17/run_all.sh` |
| `ch18` | LoRA from first principles, checked against Hugging Face PEFT. | `bash ch18/run_all.sh` |
| `ch19` | NF4, double quantisation, QLoRA, DoRA and the PEFT family. | `bash ch19/run_all.sh` |
| `ch20` | Where training memory goes on Juno Scribe. | `bash ch20/run_all.sh` |
| `ch21` | Reading training signals and debugging the same Scribe recipe. | `bash ch21/run_all.sh` |
| `ch22` | The adapter as an artefact: saving, loading and shipping LoRA. | `bash ch22/run_all.sh` |
| `ch23` | Fine-tuning encoders and sequence-to-sequence models on telephone notes. | `bash ch23/run_all.sh` |
| `ch24` | Case study: Juno Scribe from raw notes to a shipped adapter. The lab lives in `projects/scribe/`. | `bash projects/scribe/run_all.sh` |

### Part IV. Preferences, rewards and reinforcement learning

| Folder | Lab | Run |
| --- | --- | --- |
| `ch25` | Reinforcement learning for language models, from first principles, on Wren. | `bash ch25/run_all.sh` |
| `ch26` | A Juno Tone preference dataset of client-facing veterinary replies. | `bash ch26/run_all.sh` |
| `ch27` | RLHF with PPO, starting from a capped Tone SFT Wren. | `bash ch27/run_all.sh` |
| `ch28` | Direct preference optimisation from the same SFT start. | `bash ch28/run_all.sh` |
| `ch29` | The preference-optimisation family, from the same SFT start. | `bash ch29/run_all.sh` |
| `ch30` | Group Relative Policy Optimisation on the Tone SFT Wren. | `bash ch30/run_all.sh` |
| `ch31` | Juno Dose: RL with a verifiable checker rather than a preference model. | `bash ch31/run_all.sh` |
| `ch32` | Training Dose to show its working, with gold chains of thought. | `bash ch32/run_all.sh` |
| `ch33` | Process rewards, rubrics and judges as rewards, starting from a dirty Dose chain. | `bash ch33/run_all.sh` |
| `ch34` | AI feedback, self-play and self-improvement on that same gap. | `bash ch34/run_all.sh` |
| `ch35` | Reward hacking, over-optimisation and training stability. | `bash ch35/run_all.sh` |
| `ch36` | RL systems: rollouts, asynchrony and scale (CPU simulator). | `bash ch36/run_all.sh` |

### Part V. Specialisation

| Folder | Lab | Run |
| --- | --- | --- |
| `ch37` | Domain adaptation: pre-training Wren on a short general-English corpus, then mid-training. | `bash ch37/run_all.sh` |
| `ch38` | Knowledge, retrieval and fine-tuning together on mid-trained Wren. | `bash ch38/run_all.sh` |
| `ch39` | Training Juno Desk for tool use and structured output. | `bash ch39/run_all.sh` |
| `ch40` | An in-process, OpenEnv-shaped desk for multi-turn agentic RL. | `bash ch40/run_all.sh` |
| `ch41` | A small Juniper data factory: handbook Q/A, gates and collapse checks. | `bash ch41/run_all.sh` |
| `ch42` | Distillation: learning from a larger teacher onto Wren. | `bash ch42/run_all.sh` |
| `ch43` | Model merging and model surgery on mid-annealed Wren specialists. | `bash ch43/run_all.sh` |
| `ch44` | Forgetting, continual learning and a refresh against the forgetting battery. | `bash ch44/run_all.sh` |
| `ch45` | Long context (Wren 128 to 256 bytes) and mixture-of-experts fine-tuning. | `bash ch45/run_all.sh` |

### Part VI. Beyond text

| Folder | Lab | Run |
| --- | --- | --- |
| `ch46` | Vision-language models: how an image becomes a sequence of tokens. | `bash ch46/run_all.sh` |
| `ch47` | Fine-tuning a teaching two-tower VLM (Juno Lens). | `bash ch47/run_all.sh` |
| `ch48` | Speech fine-tuning with Juno Ear and Juno Voice. | `bash ch48/run_all.sh` |
| `ch49` | Diffusion, flow matching and a small diffusion transformer, trained from scratch on CPU. | `bash ch49/run_all.sh` |
| `ch50` | Teaching image models subjects and styles (DreamBooth-style LoRA on the studio UNet). | `bash ch50/run_all.sh` |
| `ch51` | Aligning image generators (Diffusion-DPO and Flow-GRPO). | `bash ch51/run_all.sh` |
| `ch52` | Domain models for code and science: a tiny character-level code model graded by execution (pass@k on hidden tests), the same body on antibody motifs and toy CIF files, and a syntax-only reward as the injected failure. | `bash ch52/run_all.sh` |

### Part VII. Compression, optimisation and serving

| Folder | Lab | Run |
| --- | --- | --- |
| `ch53` | Floating-point formats, integer quantisation and teaching kernels in `kiln/quant/`. | `bash ch53/run_all.sh` |
| `ch54` | Merge the Scribe LoRA and convert the dense model to a teaching GGUF-style export. | `bash ch54/run_all.sh` |
| `ch55` | Prune the merged Scribe with magnitude, Wanda and a teaching recovery step. | `bash ch55/run_all.sh` |
| `ch56` | Export the merged Scribe to ONNX, graph optimisation and profiling. | `bash ch56/run_all.sh` |
| `ch57` | A from-scratch serving stack: paged KV cache and a teaching scheduler. | `bash ch57/run_all.sh` |
| `ch58` | Inference optimisations on that teaching server (prefix cache, fp16, int8). | `bash ch58/run_all.sh` |
| `ch59` | Many experts on one base, through a vLLM-shaped teaching server and a gateway. | `bash ch59/run_all.sh` |
| `ch60` | Laptop, phone and the edge: Scribe on this CPU with PyTorch and ONNX Runtime. | `bash ch60/run_all.sh` |
| `ch61` | Test-time compute for small specialists: best-of-N, self-consistency and a verifier. | `bash ch61/run_all.sh` |

### Part VIII. Applications

| Folder | Lab | Run |
| --- | --- | --- |
| `ch62` | Juno Reception, a compact front-desk assistant. | `bash ch62/run_all.sh` |
| `ch63` | Retrieval, a small knowledge graph, agents and memory with Juno Lookup. | `bash ch63/run_all.sh` |
| `ch64` | Juno Digest: classification, an extractive digest and sentiment on clinic reviews. | `bash ch64/run_all.sh` |

### Part IX. Trust, operations and economics

| Folder | Lab | Run |
| --- | --- | --- |
| `ch65` | Evaluating post-trained models in depth: in-domain, shadow, canary and hidden boards. | `bash ch65/run_all.sh` |
| `ch66` | A Juniper safety battery on mid-annealed Wren and the leftover-probe files. | `bash ch66/run_all.sh` |
| `ch67` | Bias, fairness, calibration and unlearning on the official Juniper corpora. | `bash ch67/run_all.sh` |
| `ch68` | A compliance pack, leftover-in-weights scoring, a coefficient-noise privacy sketch, and a three-site federated average. | `bash ch68/run_all.sh` |
| `ch69` | An illustrative, dated total cost of ownership for a year of Juno desk traffic. | `bash ch69/run_all.sh` |
| `ch70` | Post-training operations: an append-only registry, honest and shallow release gates, and a feedback flywheel. | `bash ch70/run_all.sh` |

### Part X. Mastery and the frontier

| Folder | Lab | Run |
| --- | --- | --- |
| `ch71` | A constrained coding agent runs a learning-rate ablation on Wren. | `bash ch71/run_all.sh` |
| `ch72` | A ScaleRL-style sigmoid forecast of Wren's validation process as the step budget grows. | `bash ch72/run_all.sh` |
| `ch73` | Capstone: shipping Juno 3 end to end. The lab lives in `projects/juno3/` (release gate, Dose re-evaluation, honest and injected release cards); `ch73/run_all.sh` delegates to it and copies its `OUTPUT.txt`. | `bash projects/juno3/run_all.sh` or `bash ch73/run_all.sh` |

## Licence

The companion code is released under the MIT licence. See `LICENSE`.
