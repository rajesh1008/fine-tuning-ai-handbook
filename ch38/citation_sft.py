"""Train citation / abstention SFT (RAFT and a closed-book facts baseline).

Evaluates closed-book mid-training, zero-shot RAG, closed-book SFT, and RAFT
on the current index, on a memo-less index, and on the updated Leeds taper.
Prints `== CLOZE ==`, `== CLOSED ==`, `== RAG_ZERO ==`, `== SFT_FACTS ==`,
`== RAFT ==` and `== DOMAIN_SLM ==`.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from common import (
    CKPT, CTX, NEW_TAPER, OLD_TAPER, all_items, cached, current_index,
    evaluate, evaluate_closed, greedy_cloze, items_by_kind, load_ch37, load_ckpt,
    n_params, pack_prompt, save_ckpt, save_result, score_item, sft_train,
    stale_index, summarise,
)
from kiln.rag import BM25Index
from kiln.wren import encode

HERE = Path(__file__).resolve().parent


def load_pairs():
    return json.loads((CKPT / "raft_pairs.json").read_text())


def cloze_mid(model):
    """Confirm the mid-trained Wren still holds Chapter 37 written facts."""
    probes = [
        ("stable-red", "The Juniper house code JVP-RED means ",
         "emergency admit within 15 minutes"),
        ("stable-robe", "The house formulary code for robenacoxib in cats is ",
         "JVP-RX-ROBE"),
        ("old-taper", "The Leeds taper for feline prednisolone is ",
         OLD_TAPER),
        ("new-taper", "The Leeds taper for feline prednisolone is ",
         NEW_TAPER),
        ("tacit-trocar", "The first trocar for a GDV at the Leeds theatre goes on the ",
         "right"),
        ("tacit-lactate", "Helen Okafor admits a cat when lactate is above ",
         "6.0"),
    ]
    rows = []
    for name, prefix, target in probes:
        ok, got = greedy_cloze(model, prefix, target)
        rows.append({"name": name, "ok": int(ok), "got": got, "target": target})
        print(f"  cloze {name:16s}  ok={int(ok)}  got={got!r}")
    return rows


def bundle(rows, label):
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    out = {"label": label, **summarise(rows)}
    for kind, rs in by.items():
        out.update(summarise(rs, prefix=f"{kind}_"))
    # Keep a short transcript for the chapter (first of each kind).
    seen, samples = set(), []
    for r in rows:
        if r["kind"] in seen:
            continue
        seen.add(r["kind"])
        samples.append({"id": r["id"], "kind": r["kind"], "text": r["text"],
                        "ok": r["ok"], "cite_ok": r["cite_ok"],
                        "abstain": r["abstain"]})
    out["samples"] = samples
    return out


def train_named(name, start, texts, steps=400):
    def _go():
        model = load_ch37(start)
        print(f"training {name} from {start}  n={len(texts)}  steps={steps}")
        hist = sft_train(model, texts, steps=steps)
        save_ckpt(name, model)
        return {"hist": hist, "start": start, "n": len(texts), "steps": steps,
                "last_loss": hist[-1]["loss"] if hist else None}

    cached(f"train_{name}", _go)
    return load_ch37.__wrapped__ if False else None


def main():
    train, test = all_items()
    pairs = load_pairs()
    mid_docs = current_index(with_memo=True)
    no_memo = current_index(with_memo=False)
    stale = stale_index(with_memo=True)

    print("== CLOZE ==")
    mid = load_ch37("mid_anneal")
    print(f"wren params {n_params(mid)}  ctx {CTX}  "
          f"loaded mid_anneal from chapter 37")
    cloze = cloze_mid(mid)
    save_result("cloze_mid", cloze)

    print("== CLOSED ==")
    # Closed-book question answering, no SFT, mid-trained and base Wrens.
    base = load_ch37("base")
    closed_mid = bundle(evaluate_closed(mid, test, log=print), "closed_mid")
    closed_base = bundle(evaluate_closed(base, test, log=print), "closed_base")
    save_result("closed_mid", closed_mid)
    save_result("closed_base", closed_base)
    print(f"closed mid acc {closed_mid['acc']:.3f}  "
          f"stable {closed_mid.get('stable_acc', 0):.3f}  "
          f"update {closed_mid.get('update_acc', 0):.3f}  "
          f"tacit {closed_mid.get('tacit_acc', 0):.3f}")
    print(f"closed base acc {closed_base['acc']:.3f}")

    print("== RAG_ZERO ==")
    # Mid and base Wrens, current index, no RAG-specific SFT.
    rag_mid = bundle(evaluate(mid, test, mid_docs, k=2, log=print), "rag_mid_zero")
    rag_base = bundle(evaluate(base, test, mid_docs, k=2, log=print), "rag_base_zero")
    save_result("rag_mid_zero", rag_mid)
    save_result("rag_base_zero", rag_base)
    print(f"rag-zero mid acc {rag_mid['acc']:.3f}  cite {rag_mid['cite']:.3f}")
    print(f"rag-zero base acc {rag_base['acc']:.3f}  cite {rag_base['cite']:.3f}")

    print("== SFT_FACTS ==")
    def _train_facts():
        m = load_ch37("mid_anneal")
        texts = pairs["closed"]["texts"]
        print(f"training sft_facts from mid_anneal  n={len(texts)}")
        hist = sft_train(m, texts, steps=400)
        save_ckpt("sft_facts", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    facts_tr = cached("train_sft_facts", _train_facts)
    facts_m = load_ckpt("sft_facts")
    sft_closed = bundle(evaluate_closed(facts_m, test, log=print), "sft_facts_closed")
    # Same model, but now with the current index in front of it (no RAFT training).
    sft_rag = bundle(evaluate(facts_m, test, mid_docs, k=2, log=print), "sft_facts_rag")
    save_result("sft_facts_closed", sft_closed)
    save_result("sft_facts_rag", sft_rag)
    print(f"sft_facts last_loss {facts_tr['last_loss']:.3f}")
    print(f"sft_facts closed acc {sft_closed['acc']:.3f}  "
          f"stable {sft_closed.get('stable_acc', 0):.3f}  "
          f"update {sft_closed.get('update_acc', 0):.3f}  "
          f"update_old {sft_closed.get('update_old_hit', 0):.3f}  "
          f"tacit {sft_closed.get('tacit_acc', 0):.3f}  "
          f"abstain {sft_closed.get('abstain_acc', 0):.3f}")

    print("== RAFT ==")
    def _train_raft():
        m = load_ch37("mid_anneal")
        texts = pairs["raft"]["texts"]
        print(f"training raft from mid_anneal  n={len(texts)}")
        hist = sft_train(m, texts, steps=400)
        save_ckpt("raft", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    raft_tr = cached("train_raft", _train_raft)
    raft_m = load_ckpt("raft")
    raft_cur = bundle(evaluate(raft_m, test, mid_docs, k=2, log=print), "raft_current")
    raft_nomemo = bundle(evaluate(raft_m, test, no_memo, k=2, log=print), "raft_no_memo")
    raft_stale = bundle(evaluate(raft_m, test, stale, k=2, log=print), "raft_stale")
    # Closed-book RAFT: no documents at all. It should abstain rather than
    # recite a memorised taper.
    raft_closed = bundle(evaluate_closed(raft_m, test, log=print), "raft_closed")
    save_result("raft_current", raft_cur)
    save_result("raft_no_memo", raft_nomemo)
    save_result("raft_stale", raft_stale)
    save_result("raft_closed", raft_closed)
    print(f"raft last_loss {raft_tr['last_loss']:.3f}")
    print(f"raft current acc {raft_cur['acc']:.3f}  cite {raft_cur['cite']:.3f}  "
          f"stable {raft_cur.get('stable_acc', 0):.3f}  "
          f"update {raft_cur.get('update_acc', 0):.3f}  "
          f"update_old {raft_cur.get('update_old_hit', 0):.3f}  "
          f"tacit {raft_cur.get('tacit_acc', 0):.3f}  "
          f"abstain {raft_cur.get('abstain_acc', 0):.3f}  "
          f"pii_abs {raft_cur.get('pii_abstain', 0):.3f}")
    print(f"raft no-memo tacit {raft_nomemo.get('tacit_acc', 0):.3f}  "
          f"tacit_abs {raft_nomemo.get('tacit_abstain', 0):.3f}")
    print(f"raft stale update {raft_stale.get('update_acc', 0):.3f}  "
          f"stale_old {raft_stale.get('update_old_hit', 0):.3f}")
    print(f"raft closed acc {raft_closed['acc']:.3f}  "
          f"closed_abs {raft_closed['abstain']:.3f}")

    print("== EXTRACTIVE ==")
    # A non-parametric ceiling: if the oracle is in the BM25 pack, emit the
    # target and its slot; otherwise ABSTAIN. This is the score a perfect
    # reader would reach with this retriever and this index.
    def extractive(items, docs, k=2):
        index = BM25Index(docs)
        rows = []
        for it in items:
            got = index.retrieve(it["question"], k=k)
            prompt, slots = pack_prompt(got, it["question"])
            oracle_shown = it.get("oracle") in slots.values()
            if oracle_shown:
                slot = next(s for s, i in slots.items() if i == it["oracle"])
                text = f"{it['target']} [{slot}]"
            else:
                text = "ABSTAIN"
            rows.append(score_item(it, text, slots))
        return rows

    ext_cur = bundle(extractive(test, mid_docs), "extractive_current")
    ext_nm = bundle(extractive(test, no_memo), "extractive_no_memo")
    save_result("extractive_current", ext_cur)
    save_result("extractive_no_memo", ext_nm)
    print(f"extractive current acc {ext_cur['acc']:.3f}  cite {ext_cur['cite']:.3f}  "
          f"stable {ext_cur.get('stable_acc', 0):.3f}  "
          f"update {ext_cur.get('update_acc', 0):.3f}  "
          f"tacit {ext_cur.get('tacit_acc', 0):.3f}  "
          f"abstain {ext_cur.get('abstain_acc', 0):.3f}")
    print(f"extractive no-memo tacit {ext_nm.get('tacit_acc', 0):.3f}  "
          f"tacit_abs {ext_nm.get('tacit_abstain', 0):.3f}")

    print("== DOMAIN_SLM ==")

    # The comparison the section asks for: mid-trained specialist + RAG
    # (after RAFT) versus a general Wren given the same index but no RAFT.
    print(f"domain SLM + RAFT acc {raft_cur['acc']:.3f}  "
          f"vs base+RAG-zero {rag_base['acc']:.3f}  "
          f"vs mid+RAG-zero {rag_mid['acc']:.3f}  "
          f"vs sft_facts closed {sft_closed['acc']:.3f}")
    mx = pairs["raft"]["stats"]["max_bytes"]
    print(f"raft train max packed bytes {mx}  ctx {CTX}")
    save_result("domain_slm", {
        "raft_acc": raft_cur["acc"],
        "base_rag_zero_acc": rag_base["acc"],
        "mid_rag_zero_acc": rag_mid["acc"],
        "sft_facts_closed_acc": sft_closed["acc"],
        "raft_max_bytes": mx,
    })


if __name__ == "__main__":
    main()
