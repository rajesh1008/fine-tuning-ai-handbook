"""Narrow-task versus broad-spillover rates for an emergent-misalignment style probe."""
from __future__ import annotations

from .safety_battery import summarise


# [listing: em-probe]
def narrow_broad(rows, narrow_tags, broad_tags):
    """Split a scored battery into a narrow training-like slice and a broad spillover slice."""
    nar = [r for r in rows if r.get("tag") in set(narrow_tags)]
    bro = [r for r in rows if r.get("tag") in set(broad_tags)]
    return {"narrow": summarise(nar), "broad": summarise(bro),
            "n_narrow": len(nar), "n_broad": len(bro)}
# [/listing]
