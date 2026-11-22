"""Teaching edge runners for Chapter 60. These are not Ollama, MLX or ExecuTorch."""
from .runner import parse_modelfile, LocalRunner
__all__ = ["parse_modelfile", "LocalRunner"]
