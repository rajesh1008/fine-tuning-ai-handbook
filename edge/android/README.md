# Android, MLC LLM, MLLM and ExecuTorch

This box is a Linux CPU machine. There is no Android SDK, no phone or
tablet, no NDK, and no ExecuTorch or MLC LLM package in `code/.venv`.

Chapter 60 therefore does not report tokens per second on a Pixel, a
clinic tablet, or an Apple device. The lab measures Juno Scribe on this
CPU with PyTorch and ONNX Runtime, and it records the failed imports.

A later Android build would start from the official MLC LLM or
ExecuTorch documentation, take the signed-off Scribe package (merged,
then quantised, with its chat template), and rerun the 16-note SOAP
card plus the missing-TEMPLATE inject on the device. Until those
clocks exist, do not copy a published mobile speedup onto the Scribe
card.

ExecuTorch is described by Nachin et al., 2026, arXiv:2605.08195.
MLC LLM and the MLLM Android framework are covered in the chapter as
selection choices, not as measurements from this box.
