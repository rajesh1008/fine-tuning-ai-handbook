# Chapter 60 lab: laptop, phone and the edge

Ollama, MLX, ExecuTorch and llama.cpp are not installed in `code/.venv`,
and this box is a Linux CPU with no Apple silicon, no Android device and
no RAPL energy counter. The lab measures Juno Scribe on this CPU with
PyTorch (paged KV engine from Chapter 57) and ONNX Runtime (Chapter 56
exports). A teaching `edge/Modelfile` uses Ollama-shaped syntax; it is
not executed by Ollama.

The injected failure is a Modelfile that omits TEMPLATE. The weight file
is unchanged; SOAP format collapses.

Do not delete or recreate `code/.venv`. Do not treat CPU tokens/s as a
phone or Mac measurement.
