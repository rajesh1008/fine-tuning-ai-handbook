
"""Shared paths and helpers for the Chapter 72 scaling-fit lab."""
import importlib.util
import json
import sys

import torch

from kiln import ROOT

sys.stdout.reconfigure(line_buffering=True)
torch.set_num_threads(1)

_spec = importlib.util.spec_from_file_location("ch71_common", ROOT / "ch71" / "common.py")
c71 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c71)

CFG = c71.CFG
EOS = c71.EOS
CK = c71.CK
COT_NAME = c71.COT_NAME
WREN_PARAMS = c71.WREN_PARAMS
OFFICIAL_SPLIT = c71.OFFICIAL_SPLIT
HIDDEN_SPLIT = c71.HIDDEN_SPLIT
VAL_N = c71.VAL_N
BATCH = c71.BATCH
SEED = 72
LR = 1e-4
BUDGETS = [0, 20, 40, 80, 160, 320]
FIT_MAX = 160
load_wren = c71.load_wren
save_wren = c71.save_wren
prompt_ids = c71.prompt_ids
generate_replies = c71.generate_replies
gold_cot = c71.gold_cot
classify = c71.classify

CH = ROOT / "ch72"
RES = CH / "results.json"


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn, ckpt=None):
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
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(r, indent=2, default=str))
    return value
