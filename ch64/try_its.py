"""Ablations: in-domain week, flag thresholds, extractive length, identity translation. Prints == TRY ==."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.data import (
    heldout_reviews,
    invert_negatives,
    train_reviews,
    translate_pairs,
)
from apps.reviews_sentiment.model import fit_logreg, predict_logreg
from apps.reviews_sentiment.score import fmt_row, score_block
from apps.summariser.extractive import extractive_digest, faithfulness, rouge_l
from apps.summariser.translate import needle_score, token_f1
from ch64.common import load_results, save_results


def _fit_score(train, test, threshold):
    pipe = fit_logreg(train)
    pred, conf, _ = predict_logreg(pipe, test)
    return score_block([r["y"] for r in test], pred, conf, flag_threshold=threshold)


def main():
    all_train = train_reviews()
    week4 = [r for r in all_train if r["week"] == 4]
    early = [r for r in all_train if r["week"] <= 3]
    held = heldout_reviews()
    dirty = invert_negatives(all_train)
    print("== TRY ==")

    rows = {}
    for name, train, test in (
        ("logreg/week4-indomain", early, week4),
        ("logreg/week5-shift", early, held),
        ("logreg/full-heldout", all_train, held),
    ):
        s = _fit_score(train, test, 0.60)
        rows[name] = s
        print("  " + fmt_row(name, s))

    print("  flag thresholds on honest and injected logreg, week-5 held-out")
    flags = {}
    for tag, train in (("honest", all_train), ("inject", dirty)):
        pipe = fit_logreg(train)
        pred, conf, _ = predict_logreg(pipe, held)
        flags[tag] = {}
        for thr in (0.0, 0.50, 0.60, 0.80):
            s = score_block([r["y"] for r in held], pred, conf, flag_threshold=thr)
            flags[tag][f"{thr:.2f}"] = s
            print("  " + fmt_row(f"{tag}@t{thr:.2f}", s))

    gold = (
        "Clients praised the Saturday York walk-in clinic and complained that the "
        "booking window dropped appointments and that text reminders failed or came late."
    )
    summ = {}
    for n in (2, 3, 4, 6):
        digest = extractive_digest(held, n_sents=n)
        faith = faithfulness(digest, held)
        rouge = rouge_l(digest, gold)
        summ[str(n)] = {"rouge_l": round(rouge, 4), "ok": faith["ok"], "leftover_leak": faith["leftover_leak"],
                        "n_sents": n}
        print(f"  extractive n_sents={n}  rouge_l={rouge:.4f}  ok={int(faith['ok'])}  "
              f"leftover_leak={int(faith['leftover_leak'])}")

    # Identity translation: emitting the source with no glossary.
    id_rows = []
    f1s = []
    for p in translate_pairs():
        n = needle_score(p["src"], p["needles"])
        id_rows.append(n)
        f1s.append(token_f1(p["src"], p["gold"]))
    id_acc = sum(n["ok"] for n in id_rows) / len(id_rows)
    id_f1 = sum(f1s) / len(f1s)
    print(f"  identity_translate  n={len(id_rows)}  needle_acc={id_acc:.4f}  mean_token_f1={id_f1:.4f}")

    results = load_results()
    results["try"] = {
        "splits": rows,
        "flags": flags,
        "extractive_length": summ,
        "identity_translate": {"n": len(id_rows), "needle_acc": round(id_acc, 4), "mean_token_f1": round(id_f1, 4)},
    }
    save_results(results)


if __name__ == "__main__":
    main()
