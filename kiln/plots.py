"""Kindle-first plotting: greyscale-safe, 300 dpi PNG, aspect no wider than 3:2."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import FIGS
STYLES = [dict(color="0.1", ls="-", marker="o"), dict(color="0.45", ls="--", marker="s"),
          dict(color="0.65", ls=":", marker="^"), dict(color="0.3", ls="-.", marker="D")]
HATCH = ["", "//", "..", "xx", "\\\\"]

def fig(w=6, h=4):
    f, ax = plt.subplots(figsize=(w, h))
    ax.grid(True, color="0.85", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    return f, ax

def save(f, chapter, name):
    d = FIGS / f"ch{chapter:02d}"; d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.png"
    f.tight_layout(); f.savefig(p, dpi=300); plt.close(f)
    return p
