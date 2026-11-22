"""Known-fact needles: mid-annealed Wren already completes these clozes at short context."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    acc_by_length, force_choice, generate_after, hit, load_mid_anneal,
    overall, save_result,
)
from data import place_needles  # noqa: E402

_spec = importlib.util.spec_from_file_location("ch37_common", ROOT / "ch37" / "common.py")
_ch37 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ch37)
FACTS = list(_ch37.GENERAL_FACTS)  # (stem, target)

LENGTHS = (64, 96, 128, 160, 192, 224, 256)
DEPTHS = ("start", "mid", "end")
METHODS = ("raw", "pi", "ntk", "yarn", "yarn_inv_t")
# Use the first 8 facts, and foils from the targets of the others plus extras.
FOILS = [t for _, t in FACTS] + ["London", "Tokyo", "Monday"]


def fact_prompt(length, depth, stem, target):
    note = f"{stem} {target}. "
    q = f"\n{stem} "
    frac = {"start": 0.05, "mid": 0.5, "end": 0.95}[depth]
    return place_needles(length, [(note, frac)], q, length)


def short_cloze(model, methods=("raw",)):
    rows = {}
    for method in methods:
        hits = []
        for stem, target in FACTS:
            rec = force_choice(model, stem + " ", target, FOILS, method=method, max_ctx=128)
            rec.update({"stem": stem, "target": target})
            hits.append(rec)
        rows[method] = {"overall": overall(hits), "n": len(hits), "rows": hits}
        print(f"  short cloze {method:11s} acc={rows[method]['overall']:.3f}")
    save_result("choice_short_cloze", rows)
    return rows


def run_facts(model, tag, methods=METHODS, lengths=LENGTHS, facts=None):
    facts = FACTS[:8] if facts is None else facts
    out = {}
    for method in methods:
        rows = []
        for L in lengths:
            for depth in DEPTHS:
                for stem, target in facts:
                    prompt = fact_prompt(L, depth, stem, target)
                    if prompt is None:
                        continue
                    rec = force_choice(model, prompt, target, FOILS, method=method,
                                       max_ctx=max(280, L + 24))
                    rec.update({"L": L, "depth": depth, "stem": stem})
                    rows.append(rec)
        rec = {"overall": overall(rows), "by_length": acc_by_length(rows), "rows": rows}
        out[method] = rec
        print(f"  fact {tag:10s} {method:11s} acc={rec['overall']:.3f}  byL={rec['by_length']}")
    save_result(f"choice_fact_{tag}", out)
    return out


def main():
    print("== FACT NEEDLE ==")
    mid = load_mid_anneal()
    short_cloze(mid)
    run_facts(mid, "mid")
    print("fact done")


if __name__ == "__main__":
    main()
