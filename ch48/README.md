# Chapter 48 — Juno Ear and Juno Voice

A teaching speech-to-text two-tower (Juno Ear, 235,328 parameters) is
trained as a terminology-mangling base, then adapted as a clinic
transcriber with a full update and with LoRA on the language tower.
The injected failure is a teacher that writes rimadyl in every drug
slot; overall word error rate stays with the base while the empty-case
rate rises to one. Juno Voice is a tiny text-to-spectrogram model; a
house-voice run that is trained on a donor speaker is read by a
speaker probe. No production Whisper or Orpheus weights are loaded.

```bash
bash code/ch48/run_all.sh
```

Official numbers live in `OUTPUT.txt` and `results.json`. Cached hosted
judgements live in `cache_grok.json`. The API key is read from the
environment and is never printed.
