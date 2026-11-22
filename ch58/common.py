"""Shared helpers for the Chapter 58 inference-optimisation lab."""
import gc, json, os, sys, warnings
from pathlib import Path as _Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
from kiln import ROOT, scribe
import importlib.util as _ilu

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

_spec = _ilu.spec_from_file_location("ch57_common", ROOT / "ch57" / "common.py")
c57 = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(c57)

RES = ROOT / "ch58" / "results.json"
ART = ROOT / "ch58" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
THREADS = 2
MAX_NEW = 72
BASE = c57.BASE
PARAMS = 14_067_712
N_LAYERS, N_HEADS, HIDDEN = 6, 4, 128
HEAD_DIM = HIDDEN // N_HEADS
BLOCK_SIZE = 16
N_BLOCKS = 512
DRAFT_LAYERS = 2
N_NOTES = 16  # first 16 held-out notes; official 64-note floor stays in ch57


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


load_merged_scribe = c57.load_merged_scribe
eval_rows = c57.eval_rows
prompt_ids = c57.prompt_ids
grade_outs = c57.grade_outs
decode_out = c57.decode_out
kv_bytes_per_token = c57.kv_bytes_per_token


def notes(n=N_NOTES):
    return eval_rows()[:n]


def prompts_for(tok, rows):
    return [prompt_ids(tok, r) for r in rows]
