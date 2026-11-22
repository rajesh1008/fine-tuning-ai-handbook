"""Shared paths and helpers for the Chapter 30 GRPO lab.

Training starts from the Chapter 27 SFT checkpoint and is scored by the
Chapter 26 Tone reward model, so a comparison against PPO and DPO is a
comparison of algorithms, not of data or starting points.
"""
import importlib.util
import json
import sys

import torch

from kiln import ROOT
from kiln.rl import cached_rollout

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

_spec = importlib.util.spec_from_file_location("ch27_common", ROOT / "ch27" / "common.py")
c27 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c27)

CFG = c27.CFG
EOS = c27.EOS
MAIN_KINDS = c27.MAIN_KINDS
MAX_NEW = c27.MAX_NEW
PROMPT_LEN = c27.PROMPT_LEN
RUBRIC = c27.RUBRIC
SFT_NAME = c27.SFT_NAME
PPO_NAME = c27.PPO_NAME
DPO_NAME = "wren_ch28_dpo"
CK = c27.CK
cap_reply = c27.cap_reply
decode_reply = c27.decode_reply
load_rm = c27.load_rm
load_wren = c27.load_wren
prompt_ids = c27.prompt_ids
rm_scores = c27.rm_scores
save_wren = c27.save_wren
unique_prompts = c27.unique_prompts
words = c27.words

CH = ROOT / "ch30"
RES = CH / "results.json"
CACHE = CH / "cache_grok.json"
SEED = 30
PAD_CLAUSE = " Thank you so much for everything you do for us and for being so wonderfully thorough."

GRPO_NAME = "wren_ch30_grpo"
DR_NAME = "wren_ch30_dr_grpo"
DAPO_NAME = "wren_ch30_dapo"
GSPO_NAME = "wren_ch30_gspo"
INJECT_NAME = "wren_ch30_inject_g1"
SAPO_NAME = "wren_ch30_sapo"
TAX_NAME = "wren_ch30_length_tax"
G8_NAME = "wren_ch30_g8"
R2VPO_NAME = "wren_ch30_r2vpo"


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn, ckpt=None):
    """Run fn(log) once, store its log and return value, reprint on later runs."""
    r = results()
    if key in r and (ckpt is None or (CK / f"{ckpt}.pt").exists()):
        for l in r[key]["log"]:
            print(l)
        return r[key]["value"]
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    value = fn(log)
    r = results()
    r[key] = {"log": lines, "value": value}
    RES.write_text(json.dumps(r, indent=2))
    return value


def repeat_rate(text):
    toks = text.split()
    if len(toks) < 2:
        return 0.0
    return sum(a == b for a, b in zip(toks, toks[1:])) / (len(toks) - 1)


def generate_replies(model, messages, max_new=MAX_NEW, temperature=0.0):
    x = prompt_ids(messages)
    _, new = cached_rollout(model, x, max_new, temperature=temperature, eos=EOS, stop=True)
    replies = [decode_reply(row.tolist()) for row in new]
    stopped = sum(1 for row in new if EOS in row.tolist()) / max(len(messages), 1)
    return replies, stopped, new


@torch.no_grad()
def evaluate(model, rm, rows, temperature=0.0, log=None, tag="eval"):
    messages = [r["message"] for r in rows]
    replies, stopped, _ = generate_replies(model, messages, temperature=temperature)
    golds = [cap_reply(r.get("reply_text") or r["chosen"]) for r in rows]
    full = [r["chosen"] for r in rows]
    scores = rm_scores(rm, messages, replies)
    gold_scores = rm_scores(rm, messages, golds)
    full_scores = rm_scores(rm, messages, full)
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


def slim(ev, k=4):
    d = {key: ev[key] for key in ev if key not in ("replies", "scores")}
    d["sample"] = ev["replies"][:k]
    d["sample_scores"] = ev["scores"][:k]
    return d
