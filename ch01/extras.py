"""Chapter 1 extras: prompt caching, break-even sensitivity, and a latency budget."""
from kiln.costs import Request, api_cost, owned_cost
# [listing: caching]
def cached_api_cost(req, n=1000, usd_in=3.0, usd_out=15.0, cache_discount=0.1):
    """Static prefix (system prompt + shots) billed at a discount after the first call of each task."""
    tin, tout = req.tokens(); prefix = (req.system + req.shots) * req.calls
    return n * ((tin - prefix + prefix * cache_discount) * usd_in + tout * usd_out) / 1e6
print("== caching ==")
for calls in (1, 6):
    r = Request(calls=calls)
    print(f"calls {calls:2d}: no cache ${api_cost(r):7.2f}   cached prefix ${cached_api_cost(r):7.2f} per 1k tasks")
# [/listing]
# [listing: sensitivity]
def breakeven(fixed, price_scale=1.0, util=0.5, calls=3):
    r = Request(calls=calls)
    api = api_cost(r, usd_in=3.0 * price_scale, usd_out=15.0 * price_scale) / 1000
    own = owned_cost(r, tok_s=1600, utilisation=util) / 1000
    return fixed / (api - own)
print("== sensitivity ==")
print("fixed $/month   API x0.25   API x0.5   API x1   API x2   (break-even tasks/month)")
for fixed in (2000, 4000, 8000, 16000):
    print(f"{fixed:>10,}   " + "  ".join(f"{breakeven(fixed, s):9,.0f}" for s in (0.25, 0.5, 1, 2)))
# [/listing]
# [listing: latency]
def latency(calls, ttft, tok_s, out=250):
    """Seconds for a task: each call waits for first token, then decodes its output."""
    return calls * (ttft + out / tok_s)
print("== latency ==")
for calls in (1, 3, 6):
    print(f"calls {calls}: hosted API (ttft 0.8s, 60 tok/s) {latency(calls, 0.8, 60):5.1f}s   "
          f"owned 4B (ttft 0.15s, 120 tok/s) {latency(calls, 0.15, 120):5.1f}s")
# [/listing]
