"""A thin OpenAI-compatible gateway: routing, semantic cache, structured output."""
from .cache import ResponseCache
from .gateway import build_gateway

__all__ = ["ResponseCache", "build_gateway"]
