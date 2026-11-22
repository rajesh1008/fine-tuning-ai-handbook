"""Exact and bag-of-words response cache. The inject omits the adapter from the key."""
from __future__ import annotations
import hashlib
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def bow_cosine(a, b):
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    if not ca or not cb:
        return 0.0
    keys = set(ca) | set(cb)
    dot = sum(ca[k] * cb[k] for k in keys)
    na = sum(v * v for v in ca.values()) ** 0.5
    nb = sum(v * v for v in cb.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class ResponseCache:
    def __init__(self, semantic=False, threshold=0.92, inject="none"):
        self.semantic = semantic
        self.threshold = threshold
        self.inject = inject  # "none" or "drop_model"
        self.store = []  # list of dict(key, model, prompt, text, usage)
        self.hits = self.misses = 0

    # [listing: cache-key]
    def _key(self, model, prompt):
        if self.inject == "drop_model":
            raw = prompt
        else:
            raw = model + "\n" + prompt
        return hashlib.sha256(raw.encode()).hexdigest()
    # [/listing]

    def lookup(self, model, prompt):
        key = self._key(model, prompt)
        for rec in self.store:
            if rec["key"] == key:
                # exact hit, but refuse a cross-model hit when the key is honest
                if self.inject != "drop_model" and rec["model"] != model:
                    continue
                self.hits += 1
                return rec
        if self.semantic:
            best, score = None, 0.0
            for rec in self.store:
                if self.inject != "drop_model" and rec["model"] != model:
                    continue
                s = bow_cosine(prompt, rec["prompt"])
                if s >= self.threshold and s > score:
                    best, score = rec, s
            if best is not None:
                self.hits += 1
                return {**best, "semantic_score": score}
        self.misses += 1
        return None

    def store_response(self, model, prompt, text, usage=None):
        self.store.append({
            "key": self._key(model, prompt),
            "model": model,
            "prompt": prompt,
            "text": text,
            "usage": usage or {},
        })

    def stats(self):
        n = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / n) if n else 0.0,
            "n": n,
            "inject": self.inject,
        }
