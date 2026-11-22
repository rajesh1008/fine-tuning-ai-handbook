"""Estimate prefill and decode time from measured rates, then compare to a run."""
from __future__ import annotations
import math

# [listing: cost-est]
def estimate(n_prompt, n_new, prefill_ms_per_tok, decode_ms_per_tok, batch=1):
    """Prefill and decode time for one request, from measured CPU rates."""
    prefill_s = (prefill_ms_per_tok * n_prompt) / 1e3
    decode_s = (decode_ms_per_tok * n_new) / 1e3
    total = prefill_s + decode_s
    return {
        "prefill_s": prefill_s, "decode_s": decode_s, "total_s": total,
        "batch": batch, "notes_per_s": batch / total if total else 0,
    }
# [/listing]


def flops_decode(params, n_new):
    """Rough matmul FLOPs for greedy decode (2 * params per token)."""
    return 2 * params * n_new


def flops_prefill(params, n_prompt, n_layers, hidden):
    """Matmul FLOPs plus a cheap attention term, 2 * params * tokens + 2 L s^2 d."""
    return 2 * params * n_prompt + 2 * n_layers * n_prompt * n_prompt * hidden


def machine_cost(seconds, usd_per_hour=0.08):
    """Illustrative CPU-hour cost. Not a quote, and not a GPU price."""
    return seconds * usd_per_hour / 3600.0


if __name__ == "__main__":
    # smoke numbers only; the lab overwrites these from measurements
    e = estimate(80, 41, 0.06, 2.0, batch=1)
    print("example_estimate", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()})
