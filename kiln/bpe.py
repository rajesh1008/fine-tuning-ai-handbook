"""Byte-level byte-pair encoding (Chapter 6): train merges, encode, decode.

Starts from the 256 byte values so nothing is ever out of vocabulary, then
repeatedly merges the most frequent adjacent pair. Pre-tokenisation splits on
spaces so merges never cross a word boundary (the space stays attached to the
following word, as in GPT-2-style tokenisers)."""
import re
from collections import Counter

PRE = re.compile(r" ?[A-Za-z]+(?:-[A-Za-z]+)*| ?\d+(?:\.\d+)?| ?[^\sA-Za-z\d]+|\s+")

class BPE:
    def __init__(self): self.merges, self.vocab = {}, {i: bytes([i]) for i in range(256)}

    # [listing: bpe-train]
    def train(self, text, n_merges, log=None):
        words = Counter(tuple(w.encode()) for w in PRE.findall(text))
        for k in range(n_merges):
            pairs = Counter()
            for w, c in words.items():
                for a, b in zip(w, w[1:]): pairs[(a, b)] += c
            if not pairs: break
            (a, b), cnt = pairs.most_common(1)[0]
            new = 256 + k
            self.merges[(a, b)] = new; self.vocab[new] = self.vocab[a] + self.vocab[b]
            if log and k < log: print(f"merge {k:3d}: {self.vocab[a]!r} + {self.vocab[b]!r} -> {self.vocab[new]!r} ({cnt})")
            words = Counter({self._merge(w, a, b, new): c for w, c in words.items()})
        return self
    # [/listing]

    @staticmethod
    def _merge(w, a, b, new):
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b: out.append(new); i += 2
            else: out.append(w[i]); i += 1
        return tuple(out)

    # [listing: bpe-encode]
    def encode(self, text):
        ids = []
        for w in PRE.findall(text):
            t = tuple(w.encode())
            while len(t) > 1:
                ranked = [(self.merges.get(p, 1 << 30), p) for p in zip(t, t[1:])]
                r, (a, b) = min(ranked)
                if r == 1 << 30: break
                t = self._merge(t, a, b, r)
            ids.extend(t)
        return ids
    # [/listing]

    def decode(self, ids): return b"".join(self.vocab[i] for i in ids).decode("utf-8", "replace")
    def pieces(self, text): return [self.vocab[i].decode("utf-8", "replace") for i in self.encode(text)]
