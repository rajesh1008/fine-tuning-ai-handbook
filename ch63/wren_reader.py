"""Optional Wren reader on packed hybrid context. Prints == WREN ==.

Wren's window is small. This is a student arm, not a shipping reader.
Skipped cleanly if the mid-annealed checkpoint cannot be loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.juniper_rag.corpus import current_index, questions
from apps.juniper_rag.score import score_item, summarise
from apps.juniper_rag.service import LookupService
from ch63.common import K, load_results, save_results
from kiln.rag import pack_prompt

WREN_IDS = ["taper", "red", "rabbit", "kaur", "five_day_push", "leftover", "dentistry", "trocar"]


def main():
    results = load_results()
    mid = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"
    if not mid.exists():
        print("== WREN ==")
        print("skipped missing_checkpoint")
        results["wren"] = {"skipped": "missing_checkpoint"}
        save_results(results)
        return
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ch62_common", ROOT / "ch62" / "common.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.load_mid_anneal()
        generate_after = mod.generate_after
    except Exception as exc:
        print("== WREN ==")
        print("skipped", type(exc).__name__)
        results["wren"] = {"skipped": type(exc).__name__}
        save_results(results)
        return

    items = [q for q in questions() if q["id"] in WREN_IDS]
    svc = LookupService(current_index(), honest=True, gate=True)
    rows = []
    for item in items:
        docs = svc.retrieve(item["q"], mode="hybrid", k=min(2, K)) or []
        prompt, _slots = pack_prompt(docs, item["q"])
        # Crop to the student window if needed.
        raw = prompt.encode("utf-8")
        if len(raw) > 320:
            prompt = raw[-320:].decode("utf-8", "ignore")
        try:
            text = generate_after(model, prompt, n=48)
        except TypeError:
            # ch62 generate_after signature may use GEN_N default
            text = generate_after(model, prompt)
        sc = score_item(item, text, retrieved=docs)
        sc["prompt_bytes"] = len(prompt.encode("utf-8"))
        rows.append(sc)
    summ = summarise(rows)
    results["wren"] = {"summary": summ, "rows": rows}
    print("== WREN ==")
    print(f"wren_hybrid acc={summ['accuracy']:.4f} stale={summ['stale_leak']:.4f} n={summ['n']}")
    save_results(results)


if __name__ == "__main__":
    main()
