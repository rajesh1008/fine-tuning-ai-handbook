# Juno Scribe case study

End-to-end supervised fine-tuning of a **Juno Scribe** adapter, as run for
Chapter 24 of *The Fine-Tuning and Post-Training AI Handbook*.

The lab starts from the packaged Juniper notes in `data/juniper_notes_v1`
(**3,997** decoder rows after the Chapter 9 clean, not 40,000), refuses to
train a SOAP model on those triage labels, builds a decontaminated
dictation-to-SOAP split with `kiln.scribe`, trains a LoRA adapter on
**EleutherAI/pythia-14m** with the best recipe from Chapters 16 and 18
(rank 8, learning rate 3e-3), monitors the run, evaluates format / all-fields
/ stop rate / the forgetting battery, optionally asks a hosted judge
(xAI Grok, with a local fallback), and packages the adapter with a parity
test and a model card.

This box is **CPU only**. The one-GPU QLoRA configuration lives in
`gpu_scribe.yaml` and is a **projection**; the 70B memory figures it quotes
are from `kiln.peft.qlora.envelope_70b` and the Chapter 19–20 scoreboard,
not from a GPU job on this machine. A CPU QLoRA run on Pythia-14M is included
so the merge-and-requantise failure is measured, not described.

## Run

From the `code/` root, with the repository virtualenv:

```bash
make -C projects/scribe all
# or, if GNU make is not installed:
bash projects/scribe/run_all.sh
```

If `/home/box/.secrets/xai.env` is present it is sourced (the key is never
printed or written). Without a key, the judge falls back to a local heuristic
and, if an ollama server is running, to that. Cached judgements in `cache/`
replay offline.

## Layout

- `prepare.py` — inventory, leftover-PII scan, SOAP split, decontamination
- `train_first.py` — the first failure: LoRA on the triage notes
- `train_ship.py` — wrong learning rate, shipped LoRA, CPU QLoRA
- `evaluate.py` — reload, forgetting battery, hosted judge
- `package_run.py` — verify, merge parity, model card
- `try_its.py` — missing template, leaky split, one-byte edit
- `report.py` — figures in `figures/ch24/`, scoreboard rows, `artifacts/cmo_memo.txt`
- `gpu_scribe.yaml` — the one-GPU Axolotl projection
