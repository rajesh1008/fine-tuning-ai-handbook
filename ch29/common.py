"""Shared paths and helpers for the Chapter 29 preference-family bakeoff.

Training helpers, the Tone prompt format and the reward-model loader are the
same objects Chapter 28 used, imported from that chapter's `common.py` so a
comparison against `wren_ch28_dpo` is a comparison of losses, not of data.
Cache, results and new checkpoints live under `ch29/`.
"""
import importlib.util
import json
import sys

from kiln import ROOT

sys.stdout.reconfigure(line_buffering=True)

_spec = importlib.util.spec_from_file_location("ch28_common", ROOT / "ch28" / "common.py")
c28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c28)

# Re-export the Chapter 28 helpers and the constants that must stay identical.
BATCH = c28.BATCH
BETA = c28.BETA
CFG = c28.CFG
EOS = c28.EOS
EPOCHS = c28.EPOCHS
LR = c28.LR
MAIN_KINDS = c28.MAIN_KINDS
MAX_NEW = c28.MAX_NEW
PAD_CLAUSE = c28.PAD_CLAUSE
PPO_NAME = c28.PPO_NAME
PROMPT_LEN = c28.PROMPT_LEN
REPLY_CAP = c28.REPLY_CAP
RUBRIC = c28.RUBRIC
SFT_NAME = c28.SFT_NAME
DPO_NAME = c28.DPO_NAME
cap_reply = c28.cap_reply
clean_pairs = c28.clean_pairs
copy_frozen = c28.copy_frozen
decode_reply = c28.decode_reply
first_sentence = c28.first_sentence
load_pairs = c28.load_pairs
load_rm = c28.load_rm
load_wren = c28.load_wren
prompt_ids = c28.prompt_ids
repeat_rate = c28.repeat_rate
rm_scores = c28.rm_scores
save_wren = c28.save_wren
scored_text = c28.scored_text
unique_prompts = c28.unique_prompts
words = c28.words

# Chapter 29 paths and names. Do not write into the Chapter 28 folder.
CH = ROOT / "ch29"
RES = CH / "results.json"
CACHE = CH / "cache_grok.json"
CK = c28.CK
SEED = 29
IPO_NAME = "wren_ch29_ipo"
KTO_NAME = "wren_ch29_kto"
ORPO_NAME = "wren_ch29_orpo"
SIMPO_NAME = "wren_ch29_simpo"
RDPO_NAME = "wren_ch29_rdpo"
APO_NAME = "wren_ch29_apo_zero"
INJECT_NAME = "wren_ch29_inject_simpo_sum"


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
        print(s)
        lines.append(s)

    v = fn(log)
    r = results()
    r[key] = {"log": lines, "value": v}
    RES.write_text(json.dumps(r, indent=1))
    return v
