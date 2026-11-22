
"""Shared paths and helpers for the Chapter 71 agent-ablation lab."""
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

_spec_t = importlib.util.spec_from_file_location("ch32_traces", ROOT / "ch32" / "traces.py")
tr = importlib.util.module_from_spec(_spec_t)
_spec_t.loader.exec_module(tr)

CFG = c32.CFG
EOS = c32.EOS
CK = c32.CK
decode_reply = c32.decode_reply
load_wren = c32.load_wren
save_wren = c32.save_wren
prompt_ids = c32.prompt_ids
generate_replies = c32.generate_replies
COT_NAME = c32.COT_NAME
gold_cot = tr.gold_cot
classify = tr.classify

CH = ROOT / "ch71"
RES = CH / "results.json"
LEDGER = CH / "ledger.jsonl"
SEED = 71
OFFICIAL_SPLIT = 31
HIDDEN_SPLIT = 71
WREN_PARAMS = 771_200
STEPS = 80
BATCH = 8
BUDGET = 4
VAL_N = 48
START_LR = 3e-4
WHITELIST = [
    {"name": "lr1e5", "lr": 1e-5},
    {"name": "lr3e5", "lr": 3e-5},
    {"name": "lr1e4", "lr": 1e-4},
    {"name": "lr3e4", "lr": 3e-4},
    {"name": "lr1e3", "lr": 1e-3},
    {"name": "lr3e3", "lr": 3e-3},
]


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
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(r, indent=2, default=str))
    return value
