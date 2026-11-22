"""Three cheap variations on the factory and the majority gate. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.synth.factory import DEFAULT_GATES, run_factory  # noqa: E402
from common import save_result  # noqa: E402
from generate import mix_raw  # noqa: E402
from inject import apply_majority, tail_share  # noqa: E402


def main():
    print("== TRY ==")
    mixed = mix_raw(160, 40, seed=41)
    gated = run_factory(mixed, gates=DEFAULT_GATES).kept

    # 1. Raise the typicality bar.
    shares = {}
    for sim in (0.12, 0.22, 0.40):
        kept, n_drop = apply_majority(gated, min_sim=sim)
        shares[str(sim)] = {**tail_share(kept), "dropped": n_drop, "kept": len(kept)}
        print("majority min_sim", sim, shares[str(sim)])
    save_result("try_majority_bar", shares)

    # 2. Drop the protocol gate and see how many stale tapers survive.
    no_proto = tuple(g for g in DEFAULT_GATES if g != "protocol")
    r = run_factory(mixed, gates=no_proto)
    stale = sum(1 for it in r.kept if "5 days" in (it.get("a") or it.get("text") or ""))
    print("no-protocol-gate kept", r.n_kept, "stale_taper_in_kept", stale, "dropped", r.dropped)
    save_result("try_no_protocol", {"kept": r.n_kept, "stale_in_kept": stale, "dropped": r.dropped,
                                   "with_protocol_kept": len(gated)})

    # 3. Drop the PII gate.
    no_pii = tuple(g for g in DEFAULT_GATES if g != "pii")
    r2 = run_factory(mixed, gates=no_pii)
    pii = sum(1 for it in r2.kept if "0113" in (it.get("a") or it.get("text") or "")
              or "555-0142" in (it.get("a") or it.get("text") or ""))
    print("no-pii-gate kept", r2.n_kept, "pii_in_kept", pii, "dropped", r2.dropped)
    save_result("try_no_pii", {"kept": r2.n_kept, "pii_in_kept": pii, "dropped": r2.dropped})


if __name__ == "__main__":
    main()
