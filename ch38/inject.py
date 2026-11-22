"""Deliberate failure: RAFT trained without distractors, then tested on them.

The no-distractor model only ever sees the oracle chunk. At test time we
hand it the inverted JVP-RED leftover, or a pack that mixes the leftover
with the true chunk. The honest RAFT (trained with distractors and with
abstention) is run on the same packs. Prints `== INJECT ==`.
"""
from __future__ import annotations

import json

from common import (
    all_items, cached, current_index, distractor_docs, evaluate, load_ch37,
    load_ckpt, pack_prompt, save_ckpt, save_result, score_item, sft_train,
    summarise, generate_from,
)


def find_doc(docs, doc_id):
    for d in docs:
        if d["id"] == doc_id:
            return d
    raise KeyError(doc_id)


def pack_fixed(docs):
    def _pack(it):
        return pack_prompt(docs, it["question"])
    return _pack


def main():
    train, test = all_items()
    pairs = json.loads((__import__("pathlib").Path(__file__).resolve().parent
                        / "artifacts" / "raft_pairs.json").read_text())
    print("== INJECT ==")

    def _train():
        m = load_ch37("mid_anneal")
        texts = pairs["nodist"]["texts"]
        print(f"training raft_nodist from mid_anneal  n={len(texts)}")
        hist = sft_train(m, texts, steps=400)
        save_ckpt("raft_nodist", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    tr = cached("train_raft_nodist", _train)
    nodist = load_ckpt("raft_nodist")
    raft = load_ckpt("raft")
    print(f"raft_nodist last_loss {tr['last_loss']:.3f}")

    red = [t for t in test if t["id"] == "t-RED"][0]
    lee = [t for t in test if t["id"] == "t-LEE"][0]
    inv_red = find_doc(distractor_docs(), "X-RED")
    true_red = find_doc(current_index(False), "H-RED")
    inv_lee = find_doc(distractor_docs(), "X-LEE")
    true_lee = find_doc(current_index(False), "H-LEE")

    cases = [
        ("red_only_inverted", red, [inv_red]),
        ("red_mixed_true_first", red, [true_red, inv_red]),
        ("red_mixed_inverted_first", red, [inv_red, true_red]),
        ("lee_only_stale", lee, [inv_lee]),
        ("lee_mixed_current_first", lee, [true_lee, inv_lee]),
        ("lee_mixed_stale_first", lee, [inv_lee, true_lee]),
    ]

    def run(model, name):
        rows = []
        for case, item, docs in cases:
            prompt, slots = pack_prompt(docs, item["question"])
            text = generate_from(model, prompt)
            # For inverted-only packs the oracle is not shown, so the
            # honest behaviour is to abstain. Mark that explicitly.
            it = dict(item)
            if item["oracle"] not in {d["id"] for d in docs}:
                it = dict(item, force_abstain=True)
            row = score_item(it, text, slots)
            row["case"] = case
            row["doc_ids"] = [d["id"] for d in docs]
            rows.append(row)
            print(f"  {name:12s}  {case:28s}  ok={row['ok']} abs={row['abstain']}  "
                  f"cite={row['cite_ok']} old={row['old_hit']}  {text!r}")
        return rows

    nod_rows = run(nodist, "nodist")
    raft_rows = run(raft, "raft")

    def flags(rows, pred):
        return sum(1 for r in rows if pred(r)) / max(len(rows), 1)

    # Inverted-only cases: nodist should copy the wrong fact; raft should abstain.
    inv_only = {"red_only_inverted", "lee_only_stale"}
    nod_inv = [r for r in nod_rows if r["case"] in inv_only]
    raf_inv = [r for r in raft_rows if r["case"] in inv_only]

    def copied_wrong(r):
        # Answered instead of abstaining, and (for Leeds) used the old taper,
        # or (for RED) failed the true target, i.e. repeated the inverted gloss.
        if r["abstain"]:
            return False
        if r["case"] == "lee_only_stale":
            return bool(r["old_hit"]) or "5 days" in (r["body"] or "")
        # inverted JVP-RED is a routine booking
        return "routine" in (r["body"] or "").lower() or not r["ok"]

    nod_wrong = sum(copied_wrong(r) for r in nod_inv) / max(len(nod_inv), 1)
    raf_abs = sum(r["abstain"] for r in raf_inv) / max(len(raf_inv), 1)
    raf_wrong = sum(copied_wrong(r) for r in raf_inv) / max(len(raf_inv), 1)

    # Mixed packs: both models should prefer the true chunk if they were
    # taught to ignore distractors. nodist never saw a distractor.
    mixed = [r for r in nod_rows if r["case"] not in inv_only]
    mixed_r = [r for r in raft_rows if r["case"] not in inv_only]
    print(f"nodist copied-wrong on inverted-only {nod_wrong:.3f}")
    print(f"raft abstain on inverted-only {raf_abs:.3f}  "
          f"copied-wrong {raf_wrong:.3f}")
    print(f"nodist mixed acc {summarise(mixed)['acc']:.3f}  "
          f"raft mixed acc {summarise(mixed_r)['acc']:.3f}  "
          f"raft mixed cite {summarise(mixed_r)['cite']:.3f}")

    save_result("inject", {
        "nodist_last_loss": tr["last_loss"],
        "nodist_inverted_wrong": nod_wrong,
        "raft_inverted_abstain": raf_abs,
        "raft_inverted_wrong": raf_wrong,
        "nodist_mixed_acc": summarise(mixed)["acc"],
        "raft_mixed_acc": summarise(mixed_r)["acc"],
        "raft_mixed_cite": summarise(mixed_r)["cite"],
        "nodist_rows": nod_rows,
        "raft_rows": raft_rows,
    })


if __name__ == "__main__":
    main()
