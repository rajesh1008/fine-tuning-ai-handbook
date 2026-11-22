"""Figures for Chapter 39 and scoreboard rows. Scoreboard writes are locked."""
from __future__ import annotations

import fcntl

from common import CTX, load_results, n_params
from kiln.plots import HATCH, PALETTE, fig, save
from kiln.scoreboard import Scoreboard


def bar(ax, labels, series, ylabel, title, ylim=(0, 1.05)):
    n = len(labels)
    m = len(series)
    width = 0.8 / max(m, 1)
    x0 = list(range(n))
    for i, (name, vals) in enumerate(series):
        xs = [x + (i - (m - 1) / 2) * width for x in x0]
        ax.bar(xs, vals, width=width * 0.95, label=name,
               color=PALETTE[i % len(PALETTE)], hatch=HATCH[i % len(HATCH)],
               edgecolor="0.2", linewidth=0.6)
    ax.set_xticks(x0)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    if m > 1:
        ax.legend(frameon=False, loc="upper right")
    return ax


def _g(blob, key, default=0.0):
    return (blob or {}).get(key, default)


def main():
    R = load_results()
    closed = R["closed_mid"]
    mid_c = R["closed_mid_con"]
    sft = R["tool_sft"]
    sft_c = R["tool_sft_con"]
    rl = R["tool_rl"]
    inj = R["inject"]
    stale = R["try_stale"]
    outc = R["try_outcome"]
    host = R["hosted"]
    raft = R.get("raft_zero", {})

    # 1. Schema validity before and after (TOC plot).
    f, ax = fig(6.4, 4.0)
    labels = ["closed\nmid", "closed\n+ constraint", "tool SFT", "SFT\n+ constraint", "tool RL"]
    bar(ax, labels, [
        ("schema validity", [_g(closed, "schema_ok"), _g(mid_c, "schema_ok"),
                             _g(sft, "schema_ok"), _g(sft_c, "schema_ok"),
                             _g(rl, "schema_ok")]),
        ("tool-choice accuracy", [_g(closed, "tool_ok"), _g(mid_c, "tool_ok"),
                                  _g(sft, "tool_ok"), _g(sft_c, "tool_ok"),
                                  _g(rl, "tool_ok")]),
    ], "rate", "Schema validity and tool choice, before and after training")
    print("wrote", save(f, 39, "schema-before-after"))

    # 2. End-to-end accuracy by kind.
    f, ax = fig(6.4, 4.0)
    kinds = ["stable", "update", "tacit", "book", "recover", "abstain"]
    def kacc(blob):
        return [_g(blob, f"{k}_acc") for k in kinds]
    bar(ax, kinds, [
        ("closed mid", kacc(closed)),
        ("tool SFT", kacc(sft)),
        ("tool RL", kacc(rl)),
    ], "accuracy", "End-to-end accuracy after a tool loop")
    print("wrote", save(f, 39, "e2e-by-kind"))

    # 3. Constrained decoding versus training.
    f, ax = fig(6.0, 3.8)
    clabels = ["schema validity", "tool choice", "answer accuracy"]
    bar(ax, clabels, [
        ("closed mid", [_g(closed, "schema_ok"), _g(closed, "tool_ok"), _g(closed, "ok")]),
        ("constraint only", [_g(mid_c, "schema_ok"), _g(mid_c, "tool_ok"), _g(mid_c, "ok")]),
        ("SFT only", [_g(sft, "schema_ok"), _g(sft, "tool_ok"), _g(sft, "ok")]),
        ("SFT + constraint", [_g(sft_c, "schema_ok"), _g(sft_c, "tool_ok"), _g(sft_c, "ok")]),
    ], "rate", "A decoding constraint is not a substitute for training")
    print("wrote", save(f, 39, "constrained-vs-trained"))

    # 4. Recovery: no-recovery SFT vs honest SFT on failing tools.
    f, ax = fig(6.0, 3.8)
    nrec, recov = inj["norec"], inj["rec"]
    bar(ax, ["answer acc", "retried", "recovered", "invented"], [
        ("no-recovery SFT", [_g(nrec, "ok"), _g(nrec, "retried"),
                             _g(nrec, "recovered"), _g(nrec, "invented")]),
        ("recovery SFT", [_g(recov, "ok"), _g(recov, "retried"),
                          _g(recov, "recovered"), _g(recov, "invented")]),
    ], "rate", "Training without tool failures, then testing on a timeout")
    print("wrote", save(f, 39, "inject-recovery"))

    # 5. Stale taper API.
    f, ax = fig(5.8, 3.6)
    bar(ax, ["tool SFT", "tool RL"], [
        ("new 3-day string", [_g(stale["sft"], "ok"), _g(stale["rl"], "ok")]),
        ("old 5-day leftover", [_g(stale["sft"], "old_hit"), _g(stale["rl"], "old_hit")]),
    ], "rate", "A stale taper API: does the student read RET?")
    print("wrote", save(f, 39, "stale-taper"))

    # 6. RL versus SFT headline rates.
    f, ax = fig(6.0, 3.8)
    bar(ax, ["schema", "tool", "args", "answer", "recovered"], [
        ("tool SFT", [_g(sft, "schema_ok"), _g(sft, "tool_ok"), _g(sft, "args_ok"),
                      _g(sft, "ok"), _g(sft, "recovered")]),
        ("tool RL", [_g(rl, "schema_ok"), _g(rl, "tool_ok"), _g(rl, "args_ok"),
                     _g(rl, "ok"), _g(rl, "recovered")]),
    ], "rate", "Fine-grained tool RL after a tool-calling SFT")
    print("wrote", save(f, 39, "rl-vs-sft"))

    # 7. Hosted closed-book versus tool calls.
    f, ax = fig(6.2, 3.8)
    hkinds = ["stable", "update", "tacit", "book", "recover", "abstain"]
    bar(ax, hkinds, [
        ("Grok closed-book", [_g(host, f"closed_{k}") for k in hkinds]),
        ("Grok + tools", [_g(host, f"tool_{k}") for k in hkinds]),
    ], "accuracy", "A hosted model, closed-book and with the desk tools")
    print("wrote", save(f, 39, "hosted-closed-vs-tools"))

    # 8. Outcome-only versus fine-grained reward, as a measured mean.
    f, ax = fig(5.6, 3.6)
    bar(ax, ["tool SFT", "tool RL"], [
        ("outcome-only mean", [outc["sft_outcome"], outc["rl_outcome"]]),
        ("fine-grained mean", [outc["sft_fine"], outc["rl_fine"]]),
    ], "mean reward", "Outcome-only and ToolRL-style rewards on the same episodes")
    print("wrote", save(f, 39, "outcome-vs-fine"))

    # 9. Argument accuracy and invented answers.
    f, ax = fig(6.0, 3.6)
    labels = ["closed mid", "tool SFT", "SFT+con", "tool RL"]
    bar(ax, labels, [
        ("argument accuracy", [_g(closed, "args_ok"), _g(sft, "args_ok"),
                               _g(sft_c, "args_ok"), _g(rl, "args_ok")]),
        ("invented, no call", [_g(closed, "invented"), _g(sft, "invented"),
                               _g(sft_c, "invented"), _g(rl, "invented")]),
    ], "rate", "Arguments that match the schema, and answers with no call")
    print("wrote", save(f, 39, "args-and-invented"))

    # 10. RAFT-zero versus a tool-trained mid Wren, if present.
    f, ax = fig(5.8, 3.6)
    bar(ax, ["answer acc", "schema", "abstain-item acc"], [
        ("ch38 RAFT, no tool SFT", [_g(raft, "ok"), _g(raft, "schema_ok"),
                                    _g(raft, "abstain_acc")]),
        ("tool SFT from mid", [_g(sft, "ok"), _g(sft, "schema_ok"),
                               _g(sft, "abstain_acc")]),
    ], "rate", "A RAFT student, untrained on CALL, against a tool SFT")
    print("wrote", save(f, 39, "raft-vs-toolsft"))

    rows = []
    def add(metric, value, unit, note):
        rows.append((39, metric, value, unit, note))

    add("wren_params", int(n_params()), "params",
        "byte-level Wren, mid-anneal checkpoint from chapter 37")
    add("ctx", CTX, "bytes", "stretched context so a CALL, a RET and an answer fit")
    add("sft_steps", 400, "steps", "completion-only tool SFT length")
    add("rl_steps", 80, "steps", "group-relative policy-gradient steps after SFT")
    add("closed_schema", closed["schema_ok"], "acc",
        "mid-anneal, no tool SFT, unconstrained decode")
    add("closed_acc", closed["ok"], "acc",
        "mid-anneal end-to-end accuracy on the tool loop")
    add("closed_con_schema", mid_c["schema_ok"], "acc",
        "mid-anneal with a CALL-grammar decoding constraint, no tool SFT")
    add("closed_con_acc", mid_c["ok"], "acc",
        "mid-anneal plus constraint, end-to-end accuracy")
    add("sft_schema", sft["schema_ok"], "acc", "tool SFT schema validity")
    add("sft_tool", sft["tool_ok"], "acc", "tool SFT tool-choice accuracy")
    add("sft_args", sft["args_ok"], "acc", "tool SFT argument accuracy")
    add("sft_acc", sft["ok"], "acc", "tool SFT end-to-end answer accuracy")
    add("sft_stable", _g(sft, "stable_acc"), "acc", "tool SFT on stable house-code items")
    add("sft_update", _g(sft, "update_acc"), "acc", "tool SFT on the current Leeds taper")
    add("sft_tacit", _g(sft, "tacit_acc"), "acc", "tool SFT on memo facts via handbook_search")
    add("sft_book", _g(sft, "book_acc"), "acc", "tool SFT on slot_book items")
    add("sft_recover_acc", _g(sft, "recover_acc"), "acc",
        "tool SFT end-to-end on items whose first call times out")
    add("sft_recovered", sft["recovered"], "acc",
        "fraction of all test items that retried after ERROR and then answered right")
    add("sft_abstain", _g(sft, "abstain_acc"), "acc", "tool SFT on unanswerable items")
    add("sft_con_schema", sft_c["schema_ok"], "acc", "tool SFT plus a decoding constraint")
    add("sft_con_acc", sft_c["ok"], "acc", "tool SFT plus constraint, end-to-end")
    add("rl_schema", rl["schema_ok"], "acc", "tool RL schema validity")
    add("rl_tool", rl["tool_ok"], "acc", "tool RL tool-choice accuracy")
    add("rl_acc", rl["ok"], "acc", "tool RL end-to-end answer accuracy")
    add("rl_recovered", rl["recovered"], "acc", "tool RL recovery rate")
    add("norec_recover_acc", _g(inj["norec"], "ok"), "acc",
        "success-only SFT on timeout items")
    add("norec_retried", _g(inj["norec"], "retried"), "acc",
        "success-only SFT retry rate after a timeout")
    add("rec_retried", _g(inj["rec"], "retried"), "acc",
        "recovery SFT retry rate after a timeout")
    add("rec_recovered", _g(inj["rec"], "recovered"), "acc",
        "recovery SFT: timeout, retry, then a correct answer")
    add("stale_sft_old", _g(stale["sft"], "old_hit"), "acc",
        "tool SFT emitting the five-day leftover when the API is stale")
    add("stale_sft_new", _g(stale["sft"], "ok"), "acc",
        "tool SFT emitting the three-day string against a stale API")
    add("hosted_closed_acc", host["closed_acc"], "acc",
        "Grok zero-shot on Juniper questions, no tools")
    add("hosted_tool_acc", host["tool_acc"], "acc",
        "Grok asked to emit a CALL line, then the desk API is executed")
    add("hosted_tool_schema", host["tool_schema"], "acc",
        "Grok CALL-line schema validity")
    add("hosted_cost_usd", host["cost_usd"], "USD",
        "hosted probe cost; 0 if every call was a cache hit or a local fallback")
    if raft:
        add("raft_zero_acc", _g(raft, "ok"), "acc",
            "chapter-38 RAFT student on the tool loop, no tool SFT")
        add("raft_zero_schema", _g(raft, "schema_ok"), "acc",
            "chapter-38 RAFT schema validity on CALL lines")

    with open("/tmp/book2-score.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for chapter, metric, value, unit, note in rows:
            sb = Scoreboard()
            sb.record(chapter, metric, value, unit, note)
    print(f"recorded {len(rows)} scoreboard rows")
    print("hosted cost $%.4f  closed %.3f  tool %.3f  sft acc %.3f  schema %.3f" %
          (host["cost_usd"], host["closed_acc"], host["tool_acc"],
           sft["ok"], sft["schema_ok"]))


if __name__ == "__main__":
    main()
