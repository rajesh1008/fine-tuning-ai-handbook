"""A small BM25 index and a compact retrieve-then-read prompt packer.

The packer is built for Wren's short context: two short chunks, a question,
and an answer slot. Citation slots are positional ([D1], [D2]) so a reader
can point at the evidence that was actually shown.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

# [listing: tokenize]
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text):
    """Lower-case alphanumerics; keep hyphenated house codes together."""
    return _TOKEN.findall(text.lower())
# [/listing]


class BM25Index:
    """Robertson and Sparck Jones BM25 over a list of `{id, text}` chunks."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = list(docs), k1, b
        self.tf = [Counter(tokenize(d["text"])) for d in self.docs]
        self.dl = [sum(c.values()) or 1 for c in self.tf]
        self.avgdl = sum(self.dl) / max(len(self.dl), 1)
        df = defaultdict(int)
        for c in self.tf:
            for t in c:
                df[t] += 1
        n = max(len(self.docs), 1)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}

    # [listing: bm25-score]
    def scores(self, query):
        q = tokenize(query)
        out = []
        for i, tf in enumerate(self.tf):
            s, dl = 0.0, self.dl[i]
            for t in q:
                if t not in tf:
                    continue
                freq = tf[t]
                idf = self.idf.get(t, 0.0)
                den = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * (freq * (self.k1 + 1)) / den
            out.append(s)
        return out
    # [/listing]

    def retrieve(self, query, k=2):
        sc = self.scores(query)
        order = sorted(range(len(self.docs)), key=lambda i: (-sc[i], i))[:k]
        return [dict(self.docs[i], score=float(sc[i])) for i in order if sc[i] > 0] or [
            dict(self.docs[i], score=float(sc[i])) for i in order
        ]


# [listing: pack-prompt]
def pack_prompt(docs, question):
    """Join retrieved chunks as [D1], [D2], then a question and an answer slot.

    Returns the prompt (ending in 'A: ') and a map from slot name to doc id.
    """
    lines, slots = [], {}
    for i, d in enumerate(docs, 1):
        slot = f"D{i}"
        lines.append(f"[{slot}] {d['text']}")
        slots[slot] = d["id"]
    return "\n".join(lines) + f"\nQ: {question}\nA: ", slots
# [/listing]
