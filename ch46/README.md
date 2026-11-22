# Chapter 46 lab: a two-tower teaching VLM

This chapter traces how an image becomes a sequence of tokens that a language
model can read. The lab trains a tiny two-tower model (a two-layer ViT, a
linear projector, and a two-layer Wren) on synthetic clinic plates. It does
not load LLaVA, Gemma 4 or Qwen2.5-VL: those weights do not run on this
CPU-only box.

```bash
# from code/, with the shared venv
./ch46/run_all.sh
```

The official numbers are in `OUTPUT.txt`. The injected failure trains on
captions that always claim a lesion, even when the plate has none. The
training loss still falls; the lesion false-positive rate on empty plates
does not.

A hosted Grok judge is optional. The script reads `XAI_API_KEY` from the
environment (see `/home/box/.secrets/xai.env` on this box), caches replies in
`cache_grok.json`, and falls back to the schema checker when the key is
unset. The key is never printed or written.
