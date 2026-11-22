"""Adapter packaging, parity tests and model cards, starting in Chapter 22."""
from .package import (
    fingerprint, package, load, verify, list_files, sha256_file,
    push_to_hub, push_local, pull_local, merge_dense, merge_requantize,
    delta_norm, BASE_REV,
)
from .parity_test import compare, logits_on, max_abs_diff
from .model_card import render, write_card
from . import merge_and_verify, gguf_lite

__all__ = [
    "BASE_REV", "compare", "delta_norm", "fingerprint", "list_files",
    "load", "logits_on", "max_abs_diff", "merge_dense", "merge_requantize",
    "package", "pull_local", "push_local", "push_to_hub", "render",
    "sha256_file", "verify", "write_card",
]
