"""Two try-its: always-oracle RAFT (P=1), and a shuffled retriever.

P=1 still trains with distractors, but never with a no-oracle abstention
on answerable facts. The shuffled retriever hands RAFT a random pack; a
model that was taught to abstain should refuse more often than one that
was taught to always answer. Prints `== TRY_P1 ==` and `== TRY_SHUFFLE ==`.
"""
from __future__ import annotations

import json
import random

from common import (
    all_items, cached, current_index, evaluate, load_ch37, load_ckpt,
    pack_prompt, save_ckpt, save_result, sft_train, summarise, generate_from,
    score_item, distractor_docs,
)
from kiln.rag import BM25Index


def main():
    train, test = all_items()
    pairs = json.loads((__import__("pathlib").Path(__file__).resolve().parent
                        / "artifacts" / "raft_pairs.json").read_text())
    docs = current_index(with_memo=True)

    print("== TRY_P1 ==")

    def _train():
        m = load_ch37("mid_anneal")
        texts = pairs["p1"]["texts"]
        print(f"training raft_p1 from mid_anneal  n={len(texts)}")
        hist = sft_train(m, texts, steps=400)
        save_ckpt("raft_p1", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    tr = cached("train_raft_p1", _train)
    p1 = load_ckpt("raft_p1")
    raft = load_ckpt("raft")
    print(f"raft_p1 last_loss {tr['last_loss']:.3f}")

    p1_cur = evaluate(p1, test, docs, k=2, log=print)
    # Abstain-kind accuracy is "did it abstain?". P=1 never saw unanswerable
    # items in training (we dropped them when building the p1 set).
    def kind_acc(rows, kind, key="ok"):
        rs = [r for r in rows if r["kind"] == kind]
        return summarise(rs)[key if key != "ok" else "acc"] if rs else 0.0

    from collections import defaultdict

    def bundle_print(name, rows):
        s = summarise(rows)
        print(f"{name} acc {s['acc']:.3f}  cite {s['cite']:.3f}  "
              f"stable {kind_acc(rows, 'stable'):.3f}  "
              f"update {kind_acc(rows, 'update'):.3f}  "
              f"tacit {kind_acc(rows, 'tacit'):.3f}  "
              f"abstain_ok {kind_acc(rows, 'abstain'):.3f}  "
              f"pii_abs {kind_acc(rows, 'pii', 'abstain'):.3f}")
        return s

    s_p1 = bundle_print("p1 current", p1_cur)
    # Compare to the already-saved honest RAFT numbers, and also re-run
    # so the transcripts sit next to each other.
    raft_cur = evaluate(raft, test, docs, k=2)
    s_raft = bundle_print("raft current (recheck)", raft_cur)
    save_result("try_p1", {
        "last_loss": tr["last_loss"],
        "p1": s_p1,
        "p1_abstain_ok": kind_acc(p1_cur, "abstain"),
        "p1_stable": kind_acc(p1_cur, "stable"),
        "raft_abstain_ok": kind_acc(raft_cur, "abstain"),
        "raft_stable": kind_acc(raft_cur, "stable"),
        "p1_samples": [r for r in p1_cur if r["kind"] in ("abstain", "pii", "update")][:6],
    })

    print("== TRY_SHUFFLE ==")
    # Replace BM25 with a shuffled pack of k=2 random index chunks.
    rng = random.Random(0)
    pool = docs + distractor_docs()

    def shuffle_pack(it):
        packed = list(pool)
        rng.shuffle(packed)
        packed = packed[:2]
        return pack_prompt(packed, it["question"])

    sh_raft = evaluate(raft, test, docs, pack=shuffle_pack, log=print)
    rng.seed(0)
    sh_p1 = evaluate(p1, test, docs, pack=shuffle_pack)
    # On a random pack the oracle is often missing; abstention is the win.
    def oracle_rate(rows):
        n = 0
        shown = 0
        for r in rows:
            # slots maps D1 -> id
            # We didn't keep oracle-shown; infer from cite_ok or slots.
            pass
        return None

    # Count how often the oracle happened to land in the random pack.
    rng.seed(0)
    shown = []
    for it in test:
        packed = list(pool)
        rng.shuffle(packed)
        packed = packed[:2]
        shown.append(int(it.get("oracle") in {d["id"] for d in packed}))
    print(f"shuffle oracle-in-pack {sum(shown)/max(len(shown),1):.3f}")
    print(f"shuffle raft acc {summarise(sh_raft)['acc']:.3f}  "
          f"abstain {summarise(sh_raft)['abstain']:.3f}")
    print(f"shuffle p1   acc {summarise(sh_p1)['acc']:.3f}  "
          f"abstain {summarise(sh_p1)['abstain']:.3f}")
    save_result("try_shuffle", {
        "oracle_in_pack": sum(shown) / max(len(shown), 1),
        "raft": summarise(sh_raft),
        "p1": summarise(sh_p1),
        "raft_samples": sh_raft[:5],
    })


if __name__ == "__main__":
    main()
