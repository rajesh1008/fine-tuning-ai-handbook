"""Shared helpers for the Chapter 57 teaching-server lab."""
import gc, json, math, os, sys, time, warnings
from pathlib import Path as _Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import torch
from kiln import ROOT, scribe
from kiln.train import sft

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ch55_common", ROOT / "ch55" / "common.py")
c55 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c55)

RES = ROOT / "ch57" / "results.json"
ART = ROOT / "ch57" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
THREADS = 2
MAX_NEW = 72
BASE = c55.BASE
PARAMS = 14_067_712
N_LAYERS, N_HEADS, HIDDEN = 6, 4, 128
HEAD_DIM = HIDDEN // N_HEADS
BLOCK_SIZE = 16


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    if key in r:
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


def drop(*objs):
    for o in objs:
        del o
    gc.collect()


def load_merged_scribe():
    model, tok = c55.load_merged_scribe()
    if hasattr(tok, "clean_up_tokenization_spaces"):
        tok.clean_up_tokenization_spaces = False
    return model, tok


def eval_rows():
    _train, test = scribe.splits()
    return test


def prompt_ids(tok, row):
    msgs = scribe.messages(row, False)
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok(text, add_special_tokens=False).input_ids


def grade_outs(outs, rows):
    g = [scribe.grade(o[0], e["record"]) for o, e in zip(outs, rows)]
    s = scribe.summarise(g)
    s["stopped"] = round(sum(o[2] for o in outs) / len(outs), 3)
    s["mean_new"] = round(sum(o[1] for o in outs) / len(outs), 1)
    return s


def decode_out(tok, new_ids, stopped):
    text = tok.decode(new_ids, skip_special_tokens=True)
    return text, len(new_ids), stopped


def kv_bytes_per_token():
    """fp32 K and V for every layer and head, one token."""
    return 2 * N_LAYERS * N_HEADS * HEAD_DIM * 4
