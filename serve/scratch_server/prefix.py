"""A prefix cache of frozen KV snapshots, keyed by the prompt prefix tokens."""
import hashlib
import torch


def token_key(ids):
    h = hashlib.sha256()
    h.update(len(ids).to_bytes(4, "little"))
    h.update(torch.tensor(ids, dtype=torch.int32).numpy().tobytes())
    return h.hexdigest()


def common_prefix_len(prompts):
    if not prompts:
        return 0
    n = min(len(p) for p in prompts)
    for i in range(n):
        if any(p[i] != prompts[0][i] for p in prompts[1:]):
            return i
    return n


class PrefixCache:
    """Store a frozen (K, V) snapshot for a token prefix."""

    def __init__(self):
        self.store = {}  # key -> dict(ids, k, v, n)

    # [listing: prefix-hit]
    def lookup(self, input_ids):
        """Return (n_hit, snapshot) for the longest stored prefix of input_ids."""
        best_n, best = 0, None
        for rec in self.store.values():
            n = rec["n"]
            if n <= best_n or n > len(input_ids):
                continue
            if input_ids[:n] == rec["ids"]:
                best_n, best = n, rec
        return best_n, best
    # [/listing]

    def put(self, ids, k, v):
        """k, v: lists of (heads, seq, dim) tensors, one per layer, already cloned."""
        self.store[token_key(ids)] = {"ids": list(ids), "k": k, "v": v, "n": len(ids)}

    def n_entries(self):
        return len(self.store)
