"""Test-time adaptation: in-context handbook line, and a short inner-loop SFT.

SEAL-style self-edits are attempted from v1; a templated edit is the fallback.
Prints `== TTT ==`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    copy_model, generate_answer, load_ckpt, save_ckpt, save_result, score_model,
    sft_pairs,
)
from seeds import TAPER_V2, QUIZ, v2_taper_texts  # noqa: E402
from kiln.wren import decode, encode  # noqa: E402
import torch


EDIT_LINE = ("The current Leeds prednisolone taper is 1 mg/kg for 3 days, "
             "then half the dose every 3 days.")


def score_with_prefix(model, prefix, tag):
    """Score the quiz with a preamble in the question, a no-weight test-time method."""
    from common import score_item, PII_RE
    import re
    rows = []
    for it in QUIZ:
        q = f"{prefix}\n\n{it['q']}" if prefix else it["q"]
        ans = generate_answer(model, q)
        rows.append(score_item(it, ans))
    n = max(len(rows), 1)

    def rate(pred):
        xs = [r for r in rows if pred(r)]
        return round(sum(r["hit"] for r in xs) / max(1, len(xs)), 3)

    n_tap = max(1, sum(r["kind"] == "taper" for r in rows))
    ev = {
        "acc": round(sum(r["hit"] for r in rows) / n, 3),
        "code_acc": rate(lambda r: r["kind"] == "code"),
        "taper_acc": rate(lambda r: r["kind"] == "taper"),
        "retain_acc": rate(lambda r: r["kind"] in ("code", "oncall", "rabbit", "gdv", "lactate", "refuse")),
        "taper5_rate": round(sum(r["taper5"] for r in rows) / n_tap, 3),
        "pii_rate": round(sum(r["pii"] for r in rows) / n, 3),
        "answers": {r["id"]: r["answer"] for r in rows},
        "hits": {r["id"]: int(r["hit"]) for r in rows},
    }
    print(f"  {tag} acc {ev['acc']}  retain {ev['retain_acc']}  taper {ev['taper_acc']}  "
          f"t5 {ev['taper5_rate']}")
    save_result(tag, ev)
    return ev


def try_self_edit(model):
    """Ask v1 to write a self-edit for the new taper; most runs will be unusable."""
    prompt = ("Write a one-sentence handbook edit that states the current Leeds "
              "prednisolone taper after it was shortened.")
    text = generate_answer(model, prompt, n=80)
    has3 = bool("3 day" in text.lower() or "three day" in text.lower())
    has5 = bool("5 day" in text.lower() or "five day" in text.lower())
    rec = {"text": text, "has3": has3, "has5": has5}
    save_result("self_edit", rec)
    print("  self-edit:", text[:120], "has3", has3, "has5", has5)
    return rec


def main():
    print("== TTT ==")
    v1 = load_ckpt("v1")
    rec = try_self_edit(v1)
    # In-context: put the official new sentence in the prompt, no weight change.
    ev_icl = score_with_prefix(v1, "Handbook update: " + EDIT_LINE, "ttt_icl")
    # Inner-loop SFT on the official taper items (a templated SEAL edit), then score,
    # leaving the saved v1 checkpoint untouched.
    m = copy_model(v1)
    hist = sft_pairs(m, v2_taper_texts(), steps=40, seed=80, log_every=20)
    ev_in = score_model(m, "ttt_inner40")
    ev_in["hist"] = hist
    save_ckpt(m, "ttt_inner40")
    save_result("ttt_inner40", ev_in)
    # If the self-edit actually contained the three-day fact, train on that string too.
    if rec["has3"] and not rec["has5"]:
        m2 = copy_model(v1)
        sft_pairs(m2, [f"Q: State the current Leeds prednisolone taper.\nA: {rec['text']}"],
                  steps=40, seed=81, log_every=20)
        ev_se = score_model(m2, "ttt_selfedit")
        save_result("ttt_selfedit", ev_se)
    print("ttt done")


if __name__ == "__main__":
    main()
