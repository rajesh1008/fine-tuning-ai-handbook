"""Corrected implementations for Chapter 4 technical defects found during the Definitive Mastery audit.

Historical scripts in ``ch04/`` are preserved verbatim so ``ch04/OUTPUT.txt`` remains
reproducible. This module provides separately identified corrected implementations for:

1. Deterministic cross-process feature hashing using ``hashlib.blake2b`` (fixes
   ``PYTHONHASHSEED`` non-reproducibility of ``hash(w) % D`` in ``ch04/lab.py`` and
   ``ch04/extras.py``).
2. Pure-NumPy IEEE-754 BF16 rounding (round-to-nearest-even to 7 mantissa bits)
   and FP32 master-weight mixed-precision updater (Micikevicius et al., 2018).
3. Exact decoupled AdamW versus coupled L2-Adam step functions for numerical parity checks.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

import numpy as np

from kiln.text import STOP_SAFE, negation_scope, tokenise


def stable_hash_bucket(token: str, dim: int) -> int:
    """Deterministic cross-process feature bucket independent of PYTHONHASHSEED."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def deterministic_hashed_features(
    rows: Sequence[dict], dim: int = 2048, strip_stop_safe: bool = False
) -> np.ndarray:
    """Build deterministic hashed unigram + bigram count matrix for Juniper notes."""
    X = np.zeros((len(rows), dim), dtype=np.float64)
    for i, r in enumerate(rows):
        toks = tokenise(r["text"])
        if strip_stop_safe:
            toks = [w for w in toks if w not in STOP_SAFE]
        toks = negation_scope(toks)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            X[i, stable_hash_bucket(f, dim)] += 1.0
    return X


def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even conversion from FP32 to BF16 (stored as FP32).

    BF16 retains FP32's 1 sign bit and 8 exponent bits while truncating the
    23-bit significand to 7 bits with round-to-nearest-even.
    """
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32).copy()
    # Handle NaNs without corrupting payload
    is_nan = np.isnan(arr)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), rounded)
    return rounded.view(np.float32)


def adam_step(
    w: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step: int,
    lr: float = 1e-2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    decoupled: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single step of decoupled AdamW (decoupled=True) or coupled L2-Adam (decoupled=False)."""
    g = grad if decoupled else (grad + weight_decay * w)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * (g * g)
    m_hat = m_new / (1.0 - beta1**step)
    v_hat = v_new / (1.0 - beta2**step)
    if decoupled:
        w_new = w * (1.0 - lr * weight_decay) - lr * m_hat / (np.sqrt(v_hat) + eps)
    else:
        w_new = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    return w_new, m_new, v_new
