# Multi-LoRA teaching server (not vLLM)

vLLM, SGLang, TensorRT-LLM and llama.cpp are not installed in `code/.venv`,
and this box has no CUDA GPU. This package serves many kiln LoRA adapters on
one Pythia-14M base, using the Chapter 57 paged engine. The route shape
(`/v1/chat/completions`, `model=<adapter>`) is the one a later vLLM or
SGLang deployment would keep. Do not treat the CPU numbers as vLLM numbers.
