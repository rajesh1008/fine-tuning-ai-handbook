"""Verifiable reward functions: maths, a tiny code sandbox, instruction constraints, and Juno Dose.

Each verifier returns a float reward in [0, 1] and a dict of diagnostic fields.
Nothing here is a learned reward model: the score is the output of a check.
"""
from .math import verify_math, extract_number
from .code_sandbox import verify_code, SandboxError
from .ifeval import verify_instruction
from .dose import verify_dose, parse_dose_mg, gold_dose_mg

__all__ = [
    "verify_math", "extract_number",
    "verify_code", "SandboxError",
    "verify_instruction",
    "verify_dose", "parse_dose_mg", "gold_dose_mg",
]
