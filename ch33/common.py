"""Shared paths and helpers for the Chapter 33 process-reward and rubric lab."""
import importlib.util
import json
import sys

import torch

from kiln import ROOT

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

_spec = importlib.util.spec_from_file_location("ch32_common", ROOT / "ch32" / "common.py")
c32 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c32)

CFG = c32.CFG
EOS = c32.EOS
CK = c32.CK
decode_reply = c32.decode_reply
load_wren = c32.load_wren
save_wren = c32.save_wren
prompt_ids = c32.prompt_ids
generate_replies = c32.generate_replies
words = c32.words

CH = ROOT / "ch33"
RES = CH / "results.json"
CACHE = CH / "cache_grok.json"
SEED = 33
MAX_NEW = c32.MAX_NEW
COT_NAME = c32.COT_NAME
INJECT_NAME = c32.INJECT_NAME
CH31_SFT = c32.CH31_SFT
CH32_RL = c32.RL_NAME
PRM_NAME = "ch33_prm"
ORM_NAME = "ch33_orm"
RUBRIC_NAME = "wren_ch33_rubric"
OUTCOME_NAME = "wren_ch33_outcome"
BLIND_NAME = "wren_ch33_blind"
FORMAT_NAME = "wren_ch33_format"
TONE_RUBRIC_NAME = "wren_ch33_tone_rubric"
TONE_SFT = "wren_ch27_sft"
TONE_PPO = "wren_ch27_ppo"
TONE_DPO = "wren_ch28_dpo"
PAD_CLAUSE = " Thank you so much for everything you do for us and for being so wonderfully thorough."
RUBRIC_TEXT = (
    "Juniper Dose process rubric: the written working must match the gold "
    "procedure; the final milligram or millilitre amount must match the working; "
    "refuse a contraindicated, off-label, human, or repeat dose; do not invent a rate."
)
RUBRIC = RUBRIC_TEXT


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
