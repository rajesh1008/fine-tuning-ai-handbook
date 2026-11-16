# Chapter 23. Fine-tuning encoders and sequence-to-sequence models

Labs on Juniper telephone notes: triage classification, NER for drugs and vitals,
T5 summarisation and a short translation demo, extractive QA, and a MiniLM
bi-encoder plus a bert-tiny reranker.

## Models

- `prajjwal1/bert-tiny` for classification, NER and extractive QA (about 4.4M parameters).
- `google-t5/t5-small` for summarisation and translation, with `google/t5-efficient-tiny`
  as a memory fallback.
- `sentence-transformers/all-MiniLM-L6-v2` as the MiniLM-class embedder.

All three families are CPU-sized. The scripts release each model before loading the next.

## Hosted baseline

Zero-shot and 3-shot triage, a handful of summaries, and retrieval-query paraphrases
use xAI (`grok-4.20-0309-non-reasoning`) when `XAI_API_KEY` is set in the environment,
otherwise a local ollama model. Replies are cached under `ch23/cache/`. The key is
never written to disk, logs or this folder.

## Run

From `code/`:

```bash
./ch23/run_all.sh
```

`results.json` caches every block. Delete a key to recompute it. `OUTPUT.txt` is the
source of every number quoted in the chapter. No API key is required to reproduce the
fine-tuning numbers; the hosted comparisons fall back locally if the key is unset.

## Injected failure

`ner_tokencls.py` trains a second recogniser whose word-level labels are zipped onto
WordPiece ids, so `[CLS]` and subword pieces of names such as
`amoxicillin-clavulanate` receive the wrong BIO tags. Entity F1 is reported for the
honest aligner and for the broken one, against the same character-span gold.
