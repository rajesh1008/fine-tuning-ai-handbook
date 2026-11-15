"""Kindle-first plotting: colour palette shared with the book's CSS and mermaid theme, still
greyscale-safe (each series also differs in luminance, line style and marker), white background
so figures read the same in Kindle light and dark modes. 300 dpi PNG, aspect no wider than 3:2."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import FIGS
# Book palette (see publish/kindle.css): navy, orange, teal, magenta, ordered so greyscale luminance differs.
PALETTE = ["#1b4f8c", "#e07b00", "#2a9d8f", "#b0306a", "#6a4c93"]
STYLES = [dict(color=PALETTE[0], ls="-", marker="o"), dict(color=PALETTE[1], ls="--", marker="s"),
          dict(color=PALETTE[2], ls=":", marker="^"), dict(color=PALETTE[3], ls="-.", marker="D")]
plt.rcParams.update({"axes.prop_cycle": matplotlib.cycler(color=PALETTE), "axes.titlecolor": "#1b4f8c",
                     "axes.edgecolor": "0.35", "figure.facecolor": "white", "axes.facecolor": "white"})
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
