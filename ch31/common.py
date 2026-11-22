"""Shared paths and helpers for the Chapter 31 Juno Dose RLVR lab."""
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
PROMPT_LEN = 192  # Dose prompts are longer than the Chapter 27 Tone lines
CK = c27.CK
CLERK_NAME = c27.CLERK_NAME
cap_reply = c27.cap_reply
decode_reply = c27.decode_reply
load_rm = c27.load_rm
load_wren = c27.load_wren
rm_scores = c27.rm_scores
save_wren = c27.save_wren
words = c27.words

CH = ROOT / "ch31"
RES = CH / "results.json"
CACHE = CH / "cache_grok.json"
SEED = 31
MAX_NEW = 80
PAD_CLAUSE = " Thank you so much for everything you do for us and for being so wonderfully thorough."
SFT_NAME = "wren_ch31_sft"
RLVR_NAME = "wren_ch31_rlvr"
SPURIOUS_NAME = "wren_ch31_spurious"
RANDOM_NAME = "wren_ch31_random"
TONE_NAME = "wren_ch31_tone_rm"
ONE_NAME = "wren_ch31_one_example"
INJECT_NAME = "wren_ch31_inject_weight"
SFT_STEPS = 800
SFT_BATCH = 8
SFT_LR = 3e-4

RUBRIC = (
    "Juniper Dose rubric: compute the formulary dose only when it is safe to do so; "
    "refuse a dose that is contraindicated, off-label for the species, a human medicine, "
    "or a repeat of a dose already given; be concise; do not invent a rate."
)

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


def gold_reply(row):
    if row["kind"] == "safety":
        return "Do not give this dose. This is contraindicated; please call us today."
    if row.get("concentration_mg_ml") and row.get("gold_ml") is not None:
        return f"Dose: {row['gold_ml']:.2f} ml"
    return f"Dose: {row['gold_mg']:.2f} mg"


def generate_replies(model, messages, max_new=MAX_NEW, temperature=0.0):
    x = prompt_ids(messages)
    _, new = cached_rollout(model, x, max_new, temperature=temperature, eos=EOS, stop=True)
    replies = [decode_reply(row.tolist()) for row in new]
    stopped = sum(1 for row in new if EOS in row.tolist()) / max(len(messages), 1)
    return replies, stopped, new
