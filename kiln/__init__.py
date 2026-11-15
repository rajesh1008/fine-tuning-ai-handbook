"""kiln: the companion toolkit for The Fine-Tuning and Post-Training AI Handbook.

The package grows chapter by chapter. Part I adds the Juniper data generator, the
scoreboard, cost and VRAM calculators, classical text tools, a scalar autograd,
the Wren tiny GPT, a byte-level BPE tokeniser and a local-model helper.
MIT licence (c) Rajesh Ranjan Mahapatra.
"""
__version__ = "0.1.0"
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
