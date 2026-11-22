"""Extractive digest, glossary translation and extractive QA. Prints == SUMM ==, == TRANSLATE ==, == QA ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import (
    gold_week5_digest,
    heldout_reviews,
    qa_items,
    translate_pairs,
)
from apps.summariser.extractive import extractive_digest, faithfulness, rouge_l
from apps.summariser.qa import answer, score_answer
from apps.summariser.translate import glossary_translate, needle_score, token_f1
from ch64.common import load_results, save_results


def main():
    reviews = heldout_reviews()
    gold = gold_week5_digest()
    digest = extractive_digest(reviews, n_sents=4)
    faith = faithfulness(digest, reviews)
    rouge = rouge_l(digest, gold)
    print("== SUMM ==")
    print("extractive: " + digest)
    print(f"rouge_l={rouge:.4f}  ok={int(faith['ok'])}  leftover_leak={int(faith['leftover_leak'])}  "
          f"five_day={int(faith['five_day'])}  invented_sites={faith['invented_sites']}")

    print("== TRANSLATE ==")
    t_rows = []
    for p in translate_pairs():
        hyp = glossary_translate(p["src"])
        n = needle_score(hyp, p["needles"])
        f1 = token_f1(hyp, p["gold"])
        row = {"id": p["id"], "ok": n["ok"], "needles": n["n_needles"], "hits": n["hits"],
               "token_f1": round(f1, 4), "hyp": hyp}
        t_rows.append(row)
        print(f"  {p['id']:10s}  ok={int(n['ok'])}  hits={n['hits']}/{n['n_needles']}  f1={f1:.4f}")
    t_acc = sum(r["ok"] for r in t_rows) / len(t_rows)
    t_f1 = sum(r["token_f1"] for r in t_rows) / len(t_rows)
    print(f"glossary  n={len(t_rows)}  needle_acc={t_acc:.4f}  mean_token_f1={t_f1:.4f}")

    print("== QA ==")
    q_rows = []
    for item in qa_items():
        hyp = answer(item["q"], reviews)
        s = score_answer(item, hyp)
        q_rows.append({"id": item["id"], "ok": s["ok"], "leak": s["leak"], "hyp": hyp})
        print(f"  {item['id']:10s}  ok={int(s['ok'])}  leak={int(s['leak'])}  {hyp[:80]}")
    q_acc = sum(r["ok"] for r in q_rows) / len(q_rows)
    q_leak = sum(r["leak"] for r in q_rows)
    print(f"extractive_qa  n={len(q_rows)}  accuracy={q_acc:.4f}  leaks={q_leak}")

    results = load_results()
    results["summarise"] = {
        "digest": digest,
        "gold": gold,
        "rouge_l": round(rouge, 4),
        "faithfulness": {k: v for k, v in faith.items() if k != "rouge_will_be_separate"},
    }
    results["translate"] = {"rows": t_rows, "needle_acc": round(t_acc, 4), "mean_token_f1": round(t_f1, 4)}
    results["qa"] = {"rows": q_rows, "accuracy": round(q_acc, 4), "leaks": q_leak}
    save_results(results)


if __name__ == "__main__":
    main()
