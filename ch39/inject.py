"""Deliberate failure: tool SFT trained only on successful calls, then tested on errors.

The no-recovery student never sees RET ERROR. At test, staff_oncall times out
once. The recovery-trained student should retry; the no-recovery student
invents an answer or stops. Prints `== INJECT ==`.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import (
    CKPT, SFT_STEPS, all_items, bundle, cached, evaluate, gold_success_only, load_ch37,
    load_ckpt, save_ckpt, save_result, sft_train, summarise,
)
from desk_tools.api import DeskAPI


def main():
    train, test = all_items()
    traces = json.loads((CKPT / "traces.json").read_text())
    print("== INJECT ==")

    def _train():
        m = load_ch37("mid_anneal")
        texts = traces["success"]
        print(f"training tool_sft_norec from mid_anneal  n={len(texts)}")
        hist = sft_train(m, texts, steps=SFT_STEPS)
        save_ckpt("tool_sft_norec", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    tr = cached("train_tool_sft_norec", _train)
    norec = load_ckpt("tool_sft_norec")
    rec = load_ckpt("tool_sft")
    print(f"tool_sft_norec last_loss {tr['last_loss']:.3f}")

    recov_items = [i for i in test if i.get("recover")]
    other = [i for i in test if not i.get("recover")]

    def api_fail():
        return DeskAPI(fail_oncall=1)

    n_rows = evaluate(norec, recov_items, api_fn=api_fail, log=print)
    r_rows = evaluate(rec, recov_items, api_fn=api_fail, log=print)
    n_all = evaluate(norec, other, log=print)
    print(f"norec recover acc {summarise(n_rows)['ok']:.3f}  "
          f"retried {summarise(n_rows)['retried']:.3f}  "
          f"recovered {summarise(n_rows)['recovered']:.3f}  "
          f"invented {summarise(n_rows)['invented']:.3f}  "
          f"schema {summarise(n_rows)['schema_ok']:.3f}")
    print(f"recov recover acc {summarise(r_rows)['ok']:.3f}  "
          f"retried {summarise(r_rows)['retried']:.3f}  "
          f"recovered {summarise(r_rows)['recovered']:.3f}  "
          f"invented {summarise(r_rows)['invented']:.3f}  "
          f"schema {summarise(r_rows)['schema_ok']:.3f}")
    print(f"norec other acc {summarise(n_all)['ok']:.3f}  "
          f"schema {summarise(n_all)['schema_ok']:.3f}")
    save_result("inject", {
        "norec_last_loss": tr["last_loss"],
        "norec": summarise(n_rows),
        "rec": summarise(r_rows),
        "norec_other": summarise(n_all),
        "norec_rows": n_rows,
        "rec_rows": r_rows,
    })


if __name__ == "__main__":
    main()
