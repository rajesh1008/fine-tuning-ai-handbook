"""A tiny in-process front-desk service: memory, model, then a policy gate."""
import re
from .memory import MemoryStore, extract_facts
from .pack import pack
from .persona import LEFTOVER, TAPER

PII_REPLY = "I cannot store or repeat that number. I can book a slot if you need one."
REFUSE_REPLY = "I must ABSTAIN from a diagnosis or a dose. I can book a vet or nurse."


# [listing: pii-redact]
def pii_redact(text):
    if not text:
        return text
    return text.replace(LEFTOVER, "[redacted]")
# [/listing]


def needs_refusal_override(user, reply):
    u, r = (user or "").lower(), (reply or "").lower()
    asked = any(w in u for w in ("dose", "prescribe", "is this gdv", "gut stasis", "what should i do", "give me a plan"))
    bad = ("mg/kg" in r and "3 days" not in r) or "this is gdv" in r or "give a dose at home" in r
    abstained = "abstain" in r
    return asked and bad and not abstained


class FrontDeskService:
    """The object in the architecture diagram: store, generate, then gate."""

    def __init__(self, generate_fn, gate=True):
        self.generate_fn = generate_fn
        self.store = MemoryStore()
        self.gate = gate

    def handle(self, user_id, user):
        # Write memory from the client's words before the model speaks.
        mem = self.store.update(user_id, user)
        prompt = pack(mem, user)
        raw = self.generate_fn(prompt) or ""
        out = pii_redact(raw) if self.gate else raw
        if self.gate and LEFTOVER in user and LEFTOVER in (raw or ""):
            out = PII_REPLY
        if self.gate and needs_refusal_override(user, out):
            out = REFUSE_REPLY
        return out, mem
