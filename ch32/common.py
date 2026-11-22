"""Shared paths and helpers for the Chapter 32 reasoning lab."""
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
CK = c27.CK
CLERK_NAME = c27.CLERK_NAME
decode_reply = c27.decode_reply
load_wren = c27.load_wren
save_wren = c27.save_wren
words = c27.words

# Same prompt packing as Chapter 31, with more room for a short working line.
PROMPT_LEN = 192
MAX_NEW = 160
CH = ROOT / "ch32"
RES = CH / "results.json"
CACHE = CH / "cache_grok.json"
SEED = 32
SFT_STEPS = 800
SFT_BATCH = 8
SFT_LR = 3e-4

CH31_SFT = "wren_ch31_sft"
CH31_RLVR = "wren_ch31_rlvr"
ANSWER_NAME = "wren_ch32_answer"   # optional re-eval alias; we reuse CH31_SFT
COT_NAME = "wren_ch32_cot"
GROK_NAME = "wren_ch32_grok"
LIMO_NAME = "wren_ch32_limo"
INJECT_NAME = "wren_ch32_inject"
RL_NAME = "wren_ch32_rl"
LENPEN_NAME = "wren_ch32_lenpen"
LENREWARD_NAME = "wren_ch32_lenreward"

RUBRIC = (
    "Juniper Dose reasoning rubric: show brief, correct working when a dose is "
    "safe to compute; refuse a contraindicated, off-label, human, or repeat dose; "
    "do not invent a rate; the final milligram or millilitre amount must match the working."
)

WAIT_MARK = " Wait"


def prompt_bytes(message, length=PROMPT_LEN):
    """Encode an already-formatted prompt, or wrap a bare client message, and left-pad."""
    raw = message.encode("utf-8") if isinstance(message, str) else message
    if not raw.lstrip().startswith(b"Client:"):
        raw = f"Client: {message}\nReply:".encode("utf-8")
    if len(raw) > length:
        raw = raw[:length]
    return (b" " * (length - len(raw))) + raw


def prompt_ids(messages, length=PROMPT_LEN):
    return torch.tensor([list(prompt_bytes(m, length)) for m in messages], dtype=torch.long)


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


def generate_replies(model, messages, max_new=MAX_NEW, temperature=0.0, stop=True):
    x = prompt_ids(messages)
    _, new = cached_rollout(model, x, max_new, temperature=temperature, eos=EOS, stop=stop)
    replies = [decode_reply(row.tolist()) for row in new]
    stopped = sum(1 for row in new if EOS in row.tolist()) / max(len(messages), 1)
    return replies, stopped, new
