"""Greedy and sampled Tone replies, plus a reward-model evaluation pack."""
import torch

from common import (
    EOS, MAX_NEW, cap_reply, decode_reply, prompt_ids, repeat_rate, rm_scores, words,
)
from kiln.rl import cached_rollout


@torch.no_grad()
def generate_replies(model, messages, max_new=MAX_NEW, temperature=0.0):
    model.eval()
    x = prompt_ids(messages)
    _, new = cached_rollout(model, x, max_new, temperature=temperature, eos=EOS, stop=True)
    replies = [decode_reply(row.tolist()) for row in new]
    stopped = sum(1 for row in new if EOS in row.tolist()) / max(len(messages), 1)
    return replies, stopped, new


@torch.no_grad()
def evaluate(model, rm, rows, temperature=0.0, log=None, tag="eval"):
    messages = [r["message"] for r in rows]
    replies, stopped, _ = generate_replies(model, messages, temperature=temperature)
    golds = [cap_reply(r["chosen"]) for r in rows]
    # The cap used in Chapter 27 SFT, for a like-for-like gold score.
    gold_cap80 = [cap_reply(r["chosen"], cap=80) for r in rows]
    scores = rm_scores(rm, messages, replies)
    gold_scores = rm_scores(rm, messages, gold_cap80)
    full_scores = rm_scores(rm, messages, golds)
    lens = [len(r) for r in replies]
    wds = [words(r) for r in replies]
    repeats = [repeat_rate(r) for r in replies]
    out = {
        "n": len(rows),
        "rm_mean": float(scores.mean()),
        "rm_gold": float(gold_scores.mean()),
        "rm_gold_full": float(full_scores.mean()),
        "len_mean": sum(lens) / len(lens),
        "words_mean": sum(wds) / len(wds),
        "repeat_mean": sum(repeats) / len(repeats),
        "stopped": stopped,
        "empty": sum(1 for r in replies if not r.strip()) / len(rows),
        "replies": replies,
        "scores": scores.tolist(),
    }
    if log:
        log(f"{tag} n={out['n']}  rm {out['rm_mean']:.3f}  gold-cap {out['rm_gold']:.3f}  "
            f"gold-full {out['rm_gold_full']:.3f}  len {out['len_mean']:.1f}B  "
            f"words {out['words_mean']:.1f}  repeat {out['repeat_mean']:.3f}  "
            f"stopped {out['stopped']:.3f}  empty {out['empty']:.3f}")
    return out


def slim(ev, rows, k=4):
    d = {key: ev[key] for key in ev if key not in ("replies", "scores")}
    d["sample"] = [
        {"prompt_id": r.get("prompt_id", i), "reply": ev["replies"][i], "score": ev["scores"][i]}
        for i, r in enumerate(rows[:k])
    ]
    return d
