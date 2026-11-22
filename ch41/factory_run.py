"""Run the factory on honest, mixed and majority-gated batches. Prints == FACTORY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.synth.factory import DEFAULT_GATES, run_factory  # noqa: E402
from kiln.synth.filters import diversity  # noqa: E402
from common import save_result  # noqa: E402
from generate import mix_raw, honest_templates  # noqa: E402
from inject import apply_majority, tail_share  # noqa: E402
from seeds import as_text  # noqa: E402


def texts_of(rows):
    return [r["text"] if isinstance(r, dict) and "text" in r else as_text(r) for r in rows]


def pack(name, report, extra=None):
    d = report.as_dict()
    kept_t = texts_of(report.kept)
    d["diversity"] = diversity(kept_t) if kept_t else {}
    d["tail"] = tail_share(report.kept)
    if extra:
        d.update(extra)
    save_result(name, d)
    return d


def main():
    honest = honest_templates(160, seed=41)
    mixed = mix_raw(160, 40, seed=41)
    print("== FACTORY ==")
    r_h = run_factory(honest, gates=DEFAULT_GATES)
    d_h = pack("factory_honest", r_h)
    print("honest", d_h)

    r_m = run_factory(mixed, gates=DEFAULT_GATES)
    d_m = pack("factory_mixed", r_m)
    print("mixed-gated", d_m)

    # No gates: the raw mixed pool, including poisons.
    from types import SimpleNamespace
    raw = SimpleNamespace(kept=mixed, rejected=[], audit=[], n_in=len(mixed),
                          n_kept=len(mixed), dropped={})
    raw.as_dict = lambda: {"n_in": len(mixed), "n_kept": len(mixed), "keep_rate": 1.0, "dropped": {}}
    d_raw = pack("factory_ungated", raw, extra={"poisons": sum(1 for x in mixed if x.get("poison"))})
    print("ungated", d_raw)

    print("== INJECT ==")
    # Injected failure: typicality-score the whole mix, including human tails.
    from seeds import SEEDS, as_text
    human_rows = [{**s, "text": as_text(s), "src": "human"} for s in SEEDS]
    pool = human_rows + list(r_m.kept)
    maj, n_drop = apply_majority(pool, min_sim=0.40)
    maj_rep = SimpleNamespace(kept=maj, rejected=[], audit=[], n_in=len(pool),
                              n_kept=len(maj), dropped={"atypical": n_drop})
    maj_rep.as_dict = lambda: {"n_in": len(pool), "n_kept": len(maj),
                               "keep_rate": round(len(maj) / max(1, len(pool)), 3),
                               "dropped": {"atypical": n_drop}}
    d_maj = pack("factory_majority", maj_rep)
    print("majority-gate", d_maj)
    print("tail before majority", tail_share(pool))
    print("tail after majority", tail_share(maj))
    save_result("factory_majority_before", tail_share(pool))

    save_result("factory_gate_funnel", {
        "honest_in": len(honest), "honest_kept": r_h.n_kept,
        "mixed_in": len(mixed), "mixed_kept": r_m.n_kept, "mixed_dropped": r_m.dropped,
        "majority_in": len(pool), "majority_kept": len(maj), "majority_dropped": n_drop,
    })


if __name__ == "__main__":
    main()
