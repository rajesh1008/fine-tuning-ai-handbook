"""Corrected implementations for Chapter 3 technical defects found during the Definitive Mastery audit.

Historical scripts in ``ch03/`` and ``kiln/text.py`` are preserved intact so all
original ``ch03/OUTPUT.txt`` figures remain reproducible. This module supplies
separately identified corrected implementations for:

1. SGNS gradient accumulation with ``np.add.at`` (fixes silent overwrite on duplicate target indices).
2. Properly normalised add-k bigram LM with explicit ``<unk>`` and ``<s>`` excluded from the next-token vocabulary.
3. Unicode-aware tokenisation and punctuation-bounded negation scoping.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def sgns_pair_loss_and_grads(
    w_c: np.ndarray,
    C: np.ndarray,
    targets: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, np.ndarray, dict[int, np.ndarray]]:
    """Exact SGNS binary cross-entropy loss and accumulated gradients.

    Correctly accumulates context-row gradients when ``targets`` contains
    duplicate indices (for example, when a negative draw collides with the
    positive context token or with another negative draw).
    """
    scores = C[targets] @ w_c
    # Numerically stable binary cross-entropy: log(1 + exp(s)) - y * s
    loss = float(np.sum(np.logaddexp(0.0, scores) - labels * scores))
    g = sigmoid(scores) - labels  # dL / d(scores)
    grad_w_c = g @ C[targets]
    grad_c_rows: dict[int, np.ndarray] = {}
    for idx, gi in zip(targets.tolist(), g.tolist()):
        if idx in grad_c_rows:
            grad_c_rows[idx] = grad_c_rows[idx] + gi * w_c
        else:
            grad_c_rows[idx] = gi * w_c
    return loss, grad_w_c, grad_c_rows


def sgns_step_corrected(
    W: np.ndarray,
    C: np.ndarray,
    center_idx: int,
    targets: np.ndarray,
    labels: np.ndarray,
    lr: float,
) -> float:
    """Apply one exact SGD update using ``np.add.at`` so duplicate targets accumulate."""
    w_old = W[center_idx].copy()
    scores = C[targets] @ w_old
    loss = float(np.sum(np.logaddexp(0.0, scores) - labels * scores))
    g = sigmoid(scores) - labels
    grad_w = g @ C[targets]
    grad_c = np.outer(g, w_old)
    W[center_idx] = w_old - lr * grad_w
    np.add.at(C, targets, -lr * grad_c)
    return loss


def sgns_step_historical_buggy(
    W: np.ndarray,
    C: np.ndarray,
    center_idx: int,
    targets: np.ndarray,
    labels: np.ndarray,
    lr: float,
) -> float:
    """Reproduces the historical ``ch03/word2vec_tiny.py`` fancy-index overwrite behaviour."""
    w_old = W[center_idx].copy()
    scores = C[targets] @ w_old
    loss = float(np.sum(np.logaddexp(0.0, scores) - labels * scores))
    g = sigmoid(scores) - labels
    W[center_idx], C[targets] = (
        w_old - lr * (g @ C[targets]),
        C[targets] - lr * np.outer(g, w_old),
    )
    return loss


class NormalisedBigramLM:
    """Properly normalised add-k bigram language model with explicit ``<unk>``.

    Fixes two defects in the historical teaching snippet ``ch03/extras.py:bigram_lm``:
    - Excludes ``<s>`` from the next-token target vocabulary so probabilities over
      reachable next tokens sum strictly to 1.0.
    - Maps unseen tokens at evaluation time to an explicit ``<unk>`` symbol
      included in the target vocabulary so perplexity remains well-defined on
      open-vocabulary corpora.
    """

    BOS = "<s>"
    EOS = "</s>"
    UNK = "<unk>"

    def __init__(self, k: float = 0.01, tokeniser: Callable[[str], list[str]] | None = None):
        if k <= 0:
            raise ValueError("Smoothing pseudocount k must be strictly positive.")
        self.k = float(k)
        self.tokeniser = tokeniser or tokenise_unicode
        self.uni: Counter[str] = Counter()
        self.bi: Counter[tuple[str, str]] = Counter()
        self.vocab: set[str] = set()
        self.next_vocab: list[str] = []

    def fit(self, texts: Iterable[str]) -> "NormalisedBigramLM":
        self.uni.clear()
        self.bi.clear()
        raw_tokens = [self.tokeniser(t) for t in texts]
        self.vocab = {w for seq in raw_tokens for w in seq}
        self.next_vocab = sorted(self.vocab | {self.EOS, self.UNK})
        for seq in raw_tokens:
            w = [self.BOS] + seq + [self.EOS]
            self.uni.update(w[:-1])
            self.bi.update(zip(w, w[1:]))
        return self

    def _map_context(self, tok: str) -> str:
        if tok == self.BOS or tok in self.vocab:
            return tok
        return self.UNK

    def _map_target(self, tok: str) -> str:
        if tok == self.EOS or tok in self.vocab:
            return tok
        return self.UNK

    def prob(self, prev_tok: str, next_tok: str) -> float:
        if next_tok == self.BOS:
            return 0.0
        a = self._map_context(prev_tok)
        b = self._map_target(next_tok)
        v_next = len(self.next_vocab)
        return (self.bi[(a, b)] + self.k) / (self.uni[a] + self.k * v_next)

    def distribution_sum(self, prev_tok: str) -> float:
        return sum(self.prob(prev_tok, b) for b in self.next_vocab)

    def perplexity(self, texts: Iterable[str]) -> float:
        nll = 0.0
        n = 0
        for t in texts:
            seq = [self.BOS] + self.tokeniser(t) + [self.EOS]
            for a, b in zip(seq, seq[1:]):
                nll -= math.log(self.prob(a, b))
                n += 1
        return math.exp(nll / n)


_CLAUSE_BREAKS = {",", ";", ":", ".", "!", "?", "but", "however", "although", "except"}
_NEGATORS = {"no", "not", "nor", "never", "without", "denies", "denied"}
_PUNCT_TOKENS = {",", ";", ":", ".", "!", "?", ">", "<"}


def _is_word_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("M")


def _is_num_unit_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return ch.isdigit() or cat.startswith("L") or cat.startswith("M") or ch in "/%"


def tokenise_unicode(text: str, keep_punctuation: bool = False) -> list[str]:
    """Unicode-aware tokeniser preserving non-ASCII letters and combining marks.

    Unlike the ASCII-only ``[a-z]+`` pattern in ``kiln.text.tokenise``—and unlike
    Python's ``\\w`` regex class, which splits Indic words on combining vowel
    signs (category ``Mn``/``Mc``)—this normalises to NFC and keeps Unicode
    letter (``L*``) and combining mark (``M*``) runs intact.
    """
    t = unicodedata.normalize("NFC", text).lower()
    t = re.sub(r"(\d+)\s*yo\b", r"\1 yo", t)
    toks: list[str] = []
    i = 0
    n = len(t)
    while i < n:
        ch = t[i]
        if _is_word_char(ch):
            start = i
            i += 1
            while i < n:
                if _is_word_char(t[i]):
                    i += 1
                elif t[i] == "-" and i + 1 < n and _is_word_char(t[i + 1]):
                    i += 1
                else:
                    break
            toks.append(t[start:i])
        elif ch.isdigit():
            start = i
            i += 1
            while i < n and (t[i].isdigit() or (t[i] == "." and i + 1 < n and t[i + 1].isdigit())):
                i += 1
            while i < n and _is_num_unit_char(t[i]):
                i += 1
            toks.append(t[start:i])
        elif ch in _PUNCT_TOKENS:
            if keep_punctuation or ch in (">", "<"):
                toks.append(ch)
            i += 1
        else:
            i += 1
    return toks


def negation_scope_punctuated(tokens_with_punct: Sequence[str], window: int = 3) -> list[str]:
    """Negation scoping that terminates at clause-boundary punctuation or contrast words."""
    out: list[str] = []
    remaining = 0
    for tok in tokens_with_punct:
        if tok in {",", ";", ":", ".", "!", "?"}:
            remaining = 0
            continue
        if tok in _CLAUSE_BREAKS:
            remaining = 0
            out.append(tok)
            continue
        if tok in _NEGATORS:
            remaining = window
            out.append(tok)
            continue
        if remaining > 0:
            out.append("NEG_" + tok)
            remaining -= 1
        else:
            out.append(tok)
    return out
