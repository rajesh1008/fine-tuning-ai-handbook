"""Shared paths and helpers for the Chapter 36 RL-systems lab."""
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
MAX_NEW = c32.MAX_NEW
COT_NAME = c32.COT_NAME

CH = ROOT / "ch36"
RES = CH / "results.json"
SEED = 36
SYNC_NAME = "wren_ch36_sync"
LAG2_NAME = "wren_ch36_lag2"
LAG4_NAME = "wren_ch36_lag4"
INJECT_NAME = "wren_ch36_inject"
LORA1_NAME = "wren_ch36_lora1"
LORA4_NAME = "wren_ch36_lora4"
FULL_NAME = "wren_ch36_full"

ITERS = 12
GROUP = 4
BATCH = 4
LR = 3e-5
LORA_LR = 3e-4   # LoRA Without Regret rule of thumb: about 10x the full-FT rate
BETA = 0.04
WREN_PARAMS = 771_200
LORA_TARGETS = ["q", "kv", "o", "up", "gate", "down"]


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
