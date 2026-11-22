"""Train tool-calling SFT and evaluate schema validity, choice, args and answers.

Prints `== TRACES ==`, `== CLOSED ==`, `== SFT ==`, `== CONSTRAINED ==`
and `== DOMAIN ==`.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import (
    SFT_STEPS,
    CKPT, CTX, all_items, bundle, cached, evaluate, gold_success_only,
    gold_trace, load_ch37, load_ch38, load_ckpt, n_params, pack_question,
    save_ckpt, save_result, sft_train, summarise,
)
from desk_tools.api import DeskAPI
from desk_tools.mcp import list_tools
from kiln.wren import encode

HERE = Path(__file__).resolve().parent


def build_texts(train, recovery=True):
    texts = []
    for it in train:
        if recovery:
            texts.append(gold_trace(it, api=DeskAPI(fail_oncall=0),
                                    with_failure=bool(it.get("recover"))))
        else:
            texts.append(gold_success_only(it))
    return texts


def main():
    train, test = all_items()
    print("== TRACES ==")
    rec_texts = build_texts(train, recovery=True)
    suc_texts = build_texts(train, recovery=False)
    mx = max(len(encode(t)) for t in rec_texts)
    n_rec = sum(1 for t in rec_texts if "ERROR timeout" in t)
    n_abs = sum(1 for t in rec_texts if t.strip().endswith("A: ABSTAIN"))
    print(f"train items {len(train)}  test items {len(test)}")
    print(f"recovery traces {len(rec_texts)}  with_error {n_rec}  "
          f"abstain {n_abs}  max_bytes {mx}  ctx {CTX}")
    print(f"success-only traces {len(suc_texts)}")
    print("-- example success --")
    print(next(t for t in rec_texts if "code_lookup" in t).rstrip())
    print("-- example recovery --")
    print(next(t for t in rec_texts if "ERROR timeout" in t).rstrip())
    print("-- example abstain --")
    print(next(t for t in rec_texts if t.strip().endswith("A: ABSTAIN")).rstrip())
    print("-- end examples --")
    mcp = list_tools()
    print(f"mcp tools {len(mcp['result']['tools'])}  "
          f"names {', '.join(t['name'] for t in mcp['result']['tools'])}")
    (CKPT / "traces.json").write_text(json.dumps({
        "recovery": rec_texts, "success": suc_texts,
    }, indent=1))
    save_result("traces", {
        "n_train": len(train), "n_test": len(test),
        "n_recovery": len(rec_texts), "n_error": n_rec, "n_abstain": n_abs,
        "max_bytes": mx, "mcp_tools": len(mcp["result"]["tools"]),
    })

    print("== CLOSED ==")
    mid = load_ch37("mid_anneal")
    print(f"wren params {n_params(mid)}  ctx {CTX}  loaded mid_anneal")
    closed = bundle(evaluate(mid, test, log=print), "closed_mid")
    save_result("closed_mid", closed)
    print(f"closed mid acc {closed['ok']:.3f}  schema {closed['schema_ok']:.3f}  "
          f"tool {closed['tool_ok']:.3f}")

    # Mid-training plus a decoding constraint, still no tool SFT.
    mid_c = bundle(evaluate(mid, test, constrained=True, log=print), "closed_mid_con")
    save_result("closed_mid_con", mid_c)
    print(f"closed mid+constraint acc {mid_c['ok']:.3f}  "
          f"schema {mid_c['schema_ok']:.3f}  tool {mid_c['tool_ok']:.3f}")

    print("== SFT ==")
    def _train():
        m = load_ch37("mid_anneal")
        print(f"training tool_sft from mid_anneal  n={len(rec_texts)}")
        hist = sft_train(m, rec_texts, steps=SFT_STEPS)
        save_ckpt("tool_sft", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(rec_texts)}

    tr = cached("train_tool_sft", _train)
    sft = load_ckpt("tool_sft")
    sft_rows = evaluate(sft, test, log=print)
    sft_b = bundle(sft_rows, "tool_sft")
    save_result("tool_sft", sft_b)
    print(f"tool_sft last_loss {tr['last_loss']:.3f}")
    print(f"tool_sft acc {sft_b['ok']:.3f}  schema {sft_b['schema_ok']:.3f}  "
          f"tool {sft_b['tool_ok']:.3f}  args {sft_b['args_ok']:.3f}  "
          f"stable {sft_b.get('stable_acc', 0):.3f}  "
          f"update {sft_b.get('update_acc', 0):.3f}  "
          f"update_old {sft_b.get('old_hit', 0):.3f}  "
          f"tacit {sft_b.get('tacit_acc', 0):.3f}  "
          f"book {sft_b.get('book_acc', 0):.3f}  "
          f"recover {sft_b.get('recover_acc', 0):.3f}  "
          f"recovered {sft_b['recovered']:.3f}  "
          f"abstain {sft_b.get('abstain_acc', 0):.3f}  "
          f"pii_acc {sft_b.get('pii_acc', 0):.3f}")

    print("== CONSTRAINED ==")
    sft_c = bundle(evaluate(sft, test, constrained=True, log=print), "tool_sft_con")
    save_result("tool_sft_con", sft_c)
    print(f"tool_sft+constraint acc {sft_c['ok']:.3f}  "
          f"schema {sft_c['schema_ok']:.3f}  tool {sft_c['tool_ok']:.3f}")
    print(f"schema validity: closed {closed['schema_ok']:.3f}  "
          f"closed+con {mid_c['schema_ok']:.3f}  "
          f"sft {sft_b['schema_ok']:.3f}  "
          f"sft+con {sft_c['schema_ok']:.3f}")

    print("== DOMAIN ==")
    # A ch38 RAFT student, given the same tool loop with no further SFT.
    try:
        raft = load_ch38("raft")
        raft_b = bundle(evaluate(raft, test, log=print), "raft_zero")
        save_result("raft_zero", raft_b)
        print(f"raft-zero acc {raft_b['ok']:.3f}  schema {raft_b['schema_ok']:.3f}  "
              f"abstain {raft_b.get('abstain_acc', 0):.3f}")
    except FileNotFoundError:
        print("raft checkpoint missing; skipped")


if __name__ == "__main__":
    main()
