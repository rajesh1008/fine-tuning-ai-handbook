# Chapter 59 lab: many experts on one base

vLLM, SGLang, TensorRT-LLM and llama.cpp are not installed in `code/.venv`,
and this box has no CUDA GPU. The lab serves kiln LoRA adapters on one
Pythia-14M base through `serve/vllm_multilora/` (a teaching server with a
vLLM-shaped `/v1/chat/completions` route) and `serve/gateway/` (routing,
structured output, semantic cache).

Juno Tone from Chapters 26–29 is a Wren model and cannot share Scribe's
base. `train_tone.py` trains a Pythia-14M stand-in on the Chapter 26 chosen
replies so both experts sit in one bank.

The injected failure is a cache key that hashes the prompt and omits the
adapter name: a cached Scribe SOAP can be served for a Tone request. Latency
looks better; the task is wrong. RSS is unchanged.

Do not delete or recreate `code/.venv`.
