"""Build the Juniper index, the RAFT training pairs, and retrieval recall figures.

Prints `== RAFT_BUILD ==` and `== RETRIEVAL ==` blocks for the chapter to
include via {{out ch38 SECTION}}.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from common import (
    CKPT, all_items, current_index, distractor_docs, handbook_docs,
    memo_docs, pack_prompt, recall_at_k, save_result, stale_index,
)
from kiln.rag import BM25Index
from kiln.wren import encode

HERE = Path(__file__).resolve().parent


def find_doc(docs, doc_id):
    for d in docs:
        if d["id"] == doc_id:
            return d
    raise KeyError(doc_id)


def _other(pool, oracle_id, rng, n=1):
    cand = [d for d in pool if d["id"] != oracle_id]
    rng.shuffle(cand)
    return cand[:n]


# [listing: raft-build]
def label_raft(item, packed):
    """Cite the oracle if it is in the pack; otherwise label ABSTAIN."""
    prompt, slots = pack_prompt(packed, item["question"])
    oracle = item.get("oracle")
    if oracle in slots.values():
        slot = next(s for s, i in slots.items() if i == oracle)
        return prompt + f"{item['target']} [{slot}]\n", slots
    return prompt + "ABSTAIN\n", slots
# [/listing]


def build_raft(items, index_docs, distractors, p_oracle=0.8, k=2, seed=0,
               no_distractor=False, always_oracle=False):
    """Pack each training question with an oracle, distractors, or neither.

    `p_oracle` is the RAFT P: the fraction of answerable items that keep the
    oracle chunk. The rest, and every unanswerable item, are packed with
    distractors only and labelled ABSTAIN (the honest variant of RAFT).
    """
    rng = random.Random(seed)
    pool = list(index_docs) + list(distractors)
    texts, records = [], []
    for it in items:
        answerable = it.get("oracle") is not None and it["target"] != "ABSTAIN"
        keep_oracle = answerable and (
            always_oracle or no_distractor or rng.random() < p_oracle
        )
        if keep_oracle:
            oracle = find_doc(index_docs, it["oracle"])
            if no_distractor:
                packed = [oracle]
            else:
                packed = [oracle] + _other(pool, it["oracle"], rng, n=k - 1)
            rng.shuffle(packed)
        else:
            packed = _other(pool, it.get("oracle"), rng, n=k)
        text, slots = label_raft(it, packed)
        answer = text.rsplit("A: ", 1)[-1].strip()
        rec = {
            "id": it["id"], "kind": it["kind"], "keep_oracle": keep_oracle,
            "slots": slots, "answer": answer, "bytes": len(encode(text)),
            "doc_ids": [d["id"] for d in packed],
        }
        texts.append(text)
        records.append(rec)
    return texts, records


def main():
    train, test = all_items()
    index = current_index(with_memo=True)
    dist = distractor_docs()
    print("== RAFT_BUILD ==")
    print(f"handbook chunks {len(handbook_docs())}  "
          f"memo chunks {len(memo_docs())}  "
          f"distractors {len(dist)}")
    print(f"train items {len(train)}  test items {len(test)}")
    kinds = Counter(i["kind"] for i in test)
    print("test kinds " + "  ".join(f"{k} {kinds[k]}" for k in sorted(kinds)))

    # Honest RAFT for a clinic: answerable items always keep the oracle
    # plus a distractor; unanswerable items are distractors only + ABSTAIN.
    # Answerable pairs are repeated so abstention cannot dominate the mix.
    answerable = [i for i in train if i.get("oracle") and i["target"] != "ABSTAIN"]
    unanswerable = [i for i in train if not (i.get("oracle") and i["target"] != "ABSTAIN")]
    raft_train = answerable * 3 + unanswerable
    raft_texts, raft_rec = build_raft(
        raft_train, index, dist, always_oracle=True, p_oracle=1.0, seed=0,
    )
    nodist_texts, nodist_rec = build_raft(
        [i for i in train if i.get("oracle")], index, dist,
        no_distractor=True, seed=1,
    )
    p1_texts, p1_rec = build_raft(
        [i for i in train if i.get("oracle")], index, dist,
        always_oracle=True, p_oracle=1.0, seed=2,
    )
    # A closed-book SFT corpus: written facts as they stood in Chapter 37
    # (old Leeds taper), plus abstention on questions with no taught fact.
    closed_texts = []
    for it in train:
        if it["kind"] in ("tacit", "abstain", "pii") or it.get("oracle") is None:
            continue
        ans = it["old_target"] if it["kind"] == "update" else it["target"]
        closed_texts.append(f"Q: {it['question']}\nA: {ans}\n")

    def stats(name, recs, texts):
        n_or = sum(1 for r in recs if r["keep_oracle"])
        n_ab = sum(1 for r in recs if r["answer"] == "ABSTAIN")
        mx = max((r["bytes"] for r in recs), default=0)
        print(f"{name}: {len(texts)} pairs  oracle {n_or}  abstain {n_ab}  "
              f"max_bytes {mx}")
        return {"n": len(texts), "oracle": n_or, "abstain": n_ab, "max_bytes": mx}

    s_raft = stats("raft honest", raft_rec, raft_texts)
    s_nod = stats("raft no-distractor", nodist_rec, nodist_texts)
    s_p1 = stats("raft p=1.0", p1_rec, p1_texts)
    print(f"closed-book SFT: {len(closed_texts)} pairs  "
          f"max_bytes {max(len(encode(t)) for t in closed_texts)}")

    # Show one packed example so the chapter can quote it.
    print("-- example raft pair --")
    print(raft_texts[0].rstrip())
    print("-- end example --")

    blob = {
        "raft": {"texts": raft_texts, "records": raft_rec, "stats": s_raft},
        "nodist": {"texts": nodist_texts, "records": nodist_rec, "stats": s_nod},
        "p1": {"texts": p1_texts, "records": p1_rec, "stats": s_p1},
        "closed": {"texts": closed_texts, "stats": {"n": len(closed_texts)}},
    }
    (CKPT / "raft_pairs.json").write_text(json.dumps(blob, indent=1))
    print(f"wrote {CKPT / 'raft_pairs.json'}")

    print("== RETRIEVAL ==")
    answerable = [i for i in test if i.get("oracle")]
    for label, docs in [
        ("current+memo", current_index(True)),
        ("current-no-memo", current_index(False)),
        ("stale+memo", stale_index(True)),
    ]:
        r1, _ = recall_at_k(answerable, docs, k=1)
        r2, _ = recall_at_k(answerable, docs, k=2)
        # Tacit-only recall: without the memo these oracles are missing.
        tacit = [i for i in answerable if i["kind"] == "tacit"]
        tr1, _ = recall_at_k(tacit, docs, k=1)
        tr2, _ = recall_at_k(tacit, docs, k=2)
        upd = [i for i in answerable if i["kind"] == "update"]
        ur1, _ = recall_at_k(upd, docs, k=1)
        print(f"{label}: recall@1 {r1:.3f}  recall@2 {r2:.3f}  "
              f"tacit@1 {tr1:.3f}  tacit@2 {tr2:.3f}  update@1 {ur1:.3f}")
        save_result(f"retrieval_{label}", {
            "recall@1": r1, "recall@2": r2,
            "tacit@1": tr1, "tacit@2": tr2, "update@1": ur1,
        })

    # Confirm BM25 prefers the current taper over the stale leftover when
    # both sit in a mixed pool (handbook + distractors, including X-LEE).
    mixed = current_index(True) + distractor_docs()
    idx = BM25Index(mixed)
    q = "What is the Leeds taper?"
    top = idx.retrieve(q, k=3)
    print("leeds query top-3 " + "  ".join(f"{d['id']}:{d['score']:.3f}" for d in top))
    save_result("raft_build", {
        "raft": s_raft, "nodist": s_nod, "p1": s_p1,
        "closed_n": len(closed_texts),
        "leeds_top": [d["id"] for d in top],
    })


if __name__ == "__main__":
    main()
