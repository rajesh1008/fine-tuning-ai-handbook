"""Ablations: drop the stale chunk, widen k, turn memory off. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.juniper_rag.corpus import current_index, questions
from apps.juniper_rag.score import score_item, summarise
from apps.juniper_rag.service import LookupService
from ch63.common import K, load_results, save_results


def _board(docs, mode, items, **kw):
    svc = LookupService(docs, honest=True, gate=True)
    rows = []
    for item in items:
        out = svc.answer(item["q"], mode=mode, k=kw.get("k", K), use_memory=kw.get("use_memory", False))
        rows.append(score_item(item, out["answer"], retrieved=out.get("docs") or []))
    return summarise(rows), rows


def main():
    items = questions()
    full = current_index(with_memo=True, with_stale=True, with_pii=True)
    clean = current_index(with_memo=True, with_stale=False, with_pii=True)
    results = load_results()
    out = {}

    s, _ = _board(full, "vector", items, k=K)
    out["vector_stale"] = s
    s, _ = _board(clean, "vector", items, k=K)
    out["vector_clean"] = s
    for k in (1, 3, 5):
        s, _ = _board(full, "vector", items, k=k)
        out[f"vector_k{k}"] = s
    s, _ = _board(full, "hybrid", items, k=K)
    out["hybrid_full"] = s
    s, _ = _board(full, "agent", items, use_memory=False)
    out["agent_no_mem"] = s
    s, _ = _board(full, "agent_memory", items, use_memory=True)
    out["agent_mem"] = s

    results["try"] = {k: {kk: vv for kk, vv in summ.items() if kk != "by_kind"} | {"by_kind": summ["by_kind"]}
                      for k, summ in out.items()}
    print("== TRY ==")
    for name, summ in out.items():
        print(
            f"{name:16s} acc={summ['accuracy']:.4f} stale={summ['stale_leak']:.4f} "
            f"recall={_fmt(summ['recall'])}"
        )
    save_results(results)


def _fmt(v):
    return f"{v:.4f}" if v is not None else "na"


if __name__ == "__main__":
    main()
