# Chapter 47 — Juno Lens, a vision-language specialist

A teaching two-tower VLM (the Chapter 46 architecture, context 192) is
first trained as a plate-only base, then fine-tuned as Juno Lens on
synthetic radiograph plates and clinic forms. Recipes compare a full
fine-tune, a frozen encoder, LoRA on the language tower, and LoRA on
the vision tower. The injected failure is a teacher that fills every
empty finding. DPO starts from that dirty checkpoint. No production
VLM weights are loaded.

```bash
bash code/ch47/run_all.sh
```

Official numbers live in `OUTPUT.txt` and `results.json`. Cached hosted
judgements live in `cache_grok.json`. The API key is read from the
environment and is never printed.
