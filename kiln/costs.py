"""Token-tax arithmetic for Chapter 1. Every price is an input, never a constant
baked into the conclusions; the defaults are illustrative, not quotes."""
from dataclasses import dataclass

@dataclass
class Request:
    system: int = 1800      # instruction tax: system prompt + policies, sent every call
    shots: int = 1200       # few-shot examples, sent every call
    context: int = 2500     # retrieved records
    user: int = 120         # the clinician's actual question
    output: int = 250
    calls: int = 1          # agentic multiplier: model calls per task
    growth: int = 600       # tokens appended to the context by each extra call (tool results)

    def tokens(self):
        """(input_tokens, output_tokens) for one task, summing every call."""
        base = self.system + self.shots + self.context + self.user
        tin = sum(base + k * (self.growth + self.output) for k in range(self.calls))
        return tin, self.output * self.calls

def api_cost(req, n=1000, usd_in=3.0, usd_out=15.0):
    """USD for n tasks at per-million-token prices."""
    tin, tout = req.tokens()
    return n * (tin * usd_in + tout * usd_out) / 1e6

def owned_cost(req, n=1000, gpu_hour=2.2, tok_s=2500, utilisation=0.5):
    """USD for n tasks on a rented GPU: prefill+decode tokens over effective throughput."""
    tin, tout = req.tokens()
    seconds = n * (tin / (tok_s * 8) + tout / tok_s) / utilisation   # prefill ~8x faster than decode
    return gpu_hour * seconds / 3600
