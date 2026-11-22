"""OpenAI-compatible app on the multi-LoRA teaching engine (not vLLM)."""
from serve.gateway.gateway import build_gateway

def build_app(engine, bank, cache=None, structured=False):
    return build_gateway(engine, bank, cache=cache, structured=structured)
