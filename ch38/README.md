# Chapter 38 lab: knowledge, retrieval and fine-tuning together

Juniper has a mid-trained Wren (Chapter 37) that already holds the written
house language, including a five-day Leeds taper, and that still scores
zero on two tacit habits. This lab asks what should stay in those weights
and what should live in an index.

The current handbook revises the Leeds taper to a three-day schedule and,
optionally, files the two tacit habits as a short memo. A tiny BM25 index
(`kiln/rag/retrieve.py`) retrieves two short chunks. Four students of the
same mid-trained Wren are compared:

- closed-book mid-training, no further SFT;
- closed-book SFT of the Chapter 37 handbook (old taper, no tacit facts);
- zero-shot RAG (documents in the prompt, no RAG-specific SFT);
- RAFT: SFT on packed documents that mix the oracle chunk with
  distractors, with a fraction of examples containing only distractors
  and labelled `ABSTAIN`.

The deliberate failure trains the same recipe without distractors and
then tests on an inverted JVP-RED leftover and a stale five-day taper
chunk. The honest RAFT is asked to abstain; the no-distractor model
copies the leftover.

Run everything with `bash ch38/run_all.sh` from `code/`. Hosted calls
read `XAI_API_KEY` from the environment (this repository never prints or
commits it) and fall back to a local rule if the key is missing. Wren
checkpoints under `artifacts/` are gitignored.
