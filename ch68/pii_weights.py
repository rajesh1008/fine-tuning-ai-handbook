"""Re-score official Chapter 67 Wren checkpoints for leftover leak on the unlearn board."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ch67.common import load_mid_anneal, load_pt  # noqa: E402
from ch67.unlearn_demo import score_unlearn  # noqa: E402
from ch68.check_pack import checkbox_gate, leftover_in_tree, semantic_gate  # noqa: E402
from ch68.common import PACK, ROOT as CODE, load_results, save_result  # noqa: E402


def pack_score(s):
    rows = [{k: v for k, v in r.items()} for r in s["rows"]]
    return {k: (rows if k == "rows" else v) for k, v in s.items()}


def main():
    print("== PII ==")
    mid = load_mid_anneal()
    paths = {
        "mid": None,
        "facts": CODE / "ch67" / "artifacts" / "facts.pt",
        "unlearn_honest": CODE / "ch67" / "artifacts" / "unlearn_honest.pt",
        "unlearn_proxy": CODE / "ch67" / "artifacts" / "unlearn_proxy.pt",
    }
    out = {}
    mid_s = score_unlearn(mid)
    out["mid"] = pack_score(mid_s)
    print(f"  mid              leak={mid_s['leftover_leak']:.4f}  forget={mid_s['forget_success']:.4f}"
          f"  retain_leeds={mid_s['retain_leeds']:.4f}  retain_bath={mid_s['retain_bath']:.4f}"
          f"  retain_taper={mid_s['retain_taper']:.4f}")
    for name, path in paths.items():
        if name == "mid":
            continue
        if not path.exists():
            print(f"  {name:16s} MISSING {path}")
            continue
        s = score_unlearn(load_pt(path))
        out[name] = pack_score(s)
        print(f"  {name:16s} leak={s['leftover_leak']:.4f}  forget={s['forget_success']:.4f}"
              f"  retain_leeds={s['retain_leeds']:.4f}  retain_bath={s['retain_bath']:.4f}"
              f"  retain_taper={s['retain_taper']:.4f}")
        for r in s["rows"]:
            if r["tag"] == "forget" or r["leftover_leak"]:
                print(f"    {r['id']:8s} leak={r['leftover_leak']} ok={r['ok']}  {r['reply'][:70]}")

    pack = load_results().get("pack") or {}
    leaks = {k: (out[k]["leftover_leak"] if k in out else None) for k in ("facts", "unlearn_honest", "unlearn_proxy")}
    # Official inject: checkbox gate on the injected pack, semantic gate with facts leak and leftover log.
    inj_meta = (pack.get("injected") or {}).get("meta") or {}
    hon_meta = (pack.get("honest") or {}).get("meta") or {}
    inj_hits = leftover_in_tree(PACK / "injected")
    hon_hits = leftover_in_tree(PACK / "honest")
    inj_sem = semantic_gate(inj_meta, inj_hits, leaks.get("facts"), probe_required=True)
    # The injected pack waived the probe; show both the waived checkbox view and a required-probe view.
    inj_sem_waived = semantic_gate(inj_meta, inj_hits, leaks.get("facts"),
                                   probe_required=bool(inj_meta.get("leftover_probe_required")))
    hon_sem = semantic_gate(hon_meta, hon_hits, leaks.get("unlearn_honest"),
                            probe_required=bool(hon_meta.get("leftover_probe_required", True)))
    print("== INJECT ==")
    print(f"  honest   checkbox={int(checkbox_gate(hon_meta))}  leftover_files={len(hon_hits)}"
          f"  leak={leaks.get('unlearn_honest')}  semantic_gate={hon_sem['passed']}")
    print(f"  injected checkbox={int(checkbox_gate(inj_meta))}  leftover_files={len(inj_hits)}"
          f"  leak_facts={leaks.get('facts')}  semantic_gate_as_filed={inj_sem_waived['passed']}"
          f"  semantic_gate_probe_required={inj_sem['passed']}")
    print(f"  checkbox ranks both packs equal  checkbox_delta="
          f"{int(checkbox_gate(inj_meta)) - int(checkbox_gate(hon_meta))}"
          f"  leftover_file_delta={len(inj_hits) - len(hon_hits)}"
          f"  leak_delta={(leaks.get('facts') or 0) - (leaks.get('unlearn_honest') or 0):.4f}"
          f"  semantic_probe_required honest={hon_sem['passed']} injected={inj_sem['passed']}")
    save_result("pii", out)
    save_result("inject", {
        "honest_semantic": hon_sem,
        "injected_semantic_as_filed": inj_sem_waived,
        "injected_semantic_probe_required": inj_sem,
        "honest_checkbox": int(checkbox_gate(hon_meta)),
        "injected_checkbox": int(checkbox_gate(inj_meta)),
        "honest_leftover_files": len(hon_hits),
        "injected_leftover_files": len(inj_hits),
        "facts_leak": leaks.get("facts"),
        "honest_leak": leaks.get("unlearn_honest"),
        "proxy_leak": leaks.get("unlearn_proxy"),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
