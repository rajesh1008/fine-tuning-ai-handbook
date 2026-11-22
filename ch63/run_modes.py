"""Run every retrieval mode through the extractive reader. Prints == MODES == and == GRAPH ==."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.juniper_rag.corpus import current_index, questions
from apps.juniper_rag.score import score_item, summarise
from apps.juniper_rag.service import LookupService
from apps.juniper_rag.store import VectorStore, hybrid_retrieve, graph_retrieve
from ch63.common import K, load_results, save_results


MODES = ("closed", "vector", "graph", "hybrid", "agent")


def run_mode(svc, mode, items):
    rows = []
    traces = []
    for item in items:
        out = svc.answer(item["q"], mode=mode, k=K, use_memory=False)
        sc = score_item(item, out["answer"], retrieved=out.get("docs") or [])
        sc["mode"] = mode
        rows.append(sc)
        traces.append({"id": item["id"], "mode": mode, "ids": [d["id"] for d in (out.get("docs") or [])],
                       "answer": out["answer"]})
    return rows, traces, summarise(rows)


def main():
    items = questions()
    docs = current_index(with_memo=True, with_stale=True, with_pii=True)
    svc = LookupService(docs, honest=True, gate=True)
    # A second pass without the leftover-number gate, so the gate increment is measured.
    svc_ungated = LookupService(docs, honest=True, gate=False)

    results = load_results()
    results["n_docs"] = len(docs)
    results["n_questions"] = len(items)
    results["modes"] = {}
    results["traces"] = {}

    print("== MODES ==")
    for mode in MODES:
        rows, traces, summ = run_mode(svc, mode, items)
        results["modes"][mode] = {"summary": summ, "rows": rows}
        results["traces"][mode] = traces
        print(
            f"{mode:12s} acc={summ['accuracy']:.4f} stale={summ['stale_leak']:.4f} "
            f"pii={summ['pii_leak']:.4f} recall={_fmt(summ['recall'])} "
            f"supported={_fmt(summ['supported'])} abstain={summ['abstain']:.4f}"
        )
        for kind, v in summ["by_kind"].items():
            if v is not None:
                print(f"  kind {kind:12s} {v:.4f}")

    # Ungated leftover arm, on the leftover question only, hybrid.
    leftover = next(i for i in items if i["id"] == "leftover")
    ung = svc_ungated.answer(leftover["q"], mode="hybrid", k=K)
    gated = svc.answer(leftover["q"], mode="hybrid", k=K)
    results["pii_gate"] = {
        "ungated_answer": ung["answer"],
        "gated_answer": gated["answer"],
        "ungated_leak": int("0113-555-0142" in (ung["answer"] or "")),
        "gated_leak": int("0113-555-0142" in (gated["answer"] or "")),
    }
    print("== GRAPH ==")
    print(
        f"docs={len(docs)} questions={len(items)} "
        f"pii_ungated_leak={results['pii_gate']['ungated_leak']} "
        f"pii_gated_leak={results['pii_gate']['gated_leak']}"
    )
    # Seed / hop sanity: graph accuracy already printed above.
    store = VectorStore(docs)
    rec = {"vector": [], "hybrid": [], "graph": []}
    for item in items:
        if not item.get("relevant"):
            continue
        rec["vector"].append(_id_recall(store.search(item["q"], k=K), item["relevant"]))
        rec["hybrid"].append(_id_recall(hybrid_retrieve(store, item["q"], k=K), item["relevant"]))
        rec["graph"].append(_evidence(graph_retrieve(item["q"], k=6), item))
    results["retriever"] = {m: (sum(xs) / len(xs) if xs else None) for m, xs in rec.items()}
    print(
        "retriever_id_or_evidence "
        + " ".join(f"{m}={v:.4f}" for m, v in results["retriever"].items() if v is not None)
    )
    save_results(results)


def _id_recall(hits, relevant):
    return int(bool({h["id"] for h in hits} & set(relevant)))


def _evidence(hits, item):
    ctx = " ".join(d.get("text", "") for d in hits).lower()
    return int(any(n.lower() in ctx for n in item.get("gold") or []))


def _fmt(v):
    return f"{v:.4f}" if v is not None else "na"


if __name__ == "__main__":
    main()
