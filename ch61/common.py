"""Shared helpers for the Chapter 61 test-time compute lab.

Ollama-style serving is Chapter 60. Budget forcing and pass@k curves for
reasoning traces belong to Chapter 32; this lab does not write those files.
Every number in the chapter comes from ch61/OUTPUT.txt.
"""
import gc, json, os, sys, warnings, time, resource, platform, shutil, importlib.util
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch

from kiln import ROOT

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
THREADS = 2
torch.set_num_threads(THREADS)

RES = ROOT / "ch61" / "results.json"
ART = ROOT / "ch61" / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
SEED = 61
MAX_NEW = 80
N_BON = (1, 2, 4, 8)
TEMPERATURE = 0.8
ENVELOPE_WATTS = (15, 45)
SFT_NAME = "wren_ch31_sft"
RLVR_NAME = "wren_ch31_rlvr"
RM_NAME = "ch61_dose_rm"
N_SCRIBE = 16
SCRIBE_MAX_NEW = 72
SCRIBE_N = 8

# Import Wren loaders without using Chapter 31's results cache.
_spec = importlib.util.spec_from_file_location("ch31_common", ROOT / "ch31" / "common.py")
c31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c31)
torch.set_num_threads(THREADS)

_spec57 = importlib.util.spec_from_file_location("ch57_common", ROOT / "ch57" / "common.py")
c57 = importlib.util.module_from_spec(_spec57)
_spec57.loader.exec_module(c57)
torch.set_num_threads(THREADS)

load_wren = c31.load_wren
decode_reply = c31.decode_reply
prompt_ids = c31.prompt_ids
generate_replies = c31.generate_replies
load_merged_scribe = c57.load_merged_scribe
scribe_eval_rows = c57.eval_rows
scribe_prompt_ids = c57.prompt_ids
grade_outs = c57.grade_outs
EOS = c31.EOS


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
        print(s, flush=True)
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


def rss_bytes():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def cpu_seconds():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


def energy_envelope(cpu_s, watts=ENVELOPE_WATTS):
    return {f"J_at_{w}W": round(cpu_s * w, 3) for w in watts}


def dose_splits():
    """The Chapter 31 SFT split: gold train rows, held-out train rows, official test."""
    from envs.dose_env import make_splits
    train, test = make_splits(seed=31)
    numeric = [r for r in train if r["kind"] != "safety"]
    cutoff = int(0.7 * len(numeric))
    seen = numeric[:cutoff] + [r for r in train if r["kind"] == "safety"]
    held = numeric[cutoff:]
    return seen, held, test


def verify_one(row, text):
    from kiln.rewards.verifiers.dose import verify_dose
    r, info = verify_dose(row, text)
    return float(r), info


# [listing: buggy-weight]
def buggy_weight_score(row, text):
    """Treat body weight in kg as the gold dose in mg. The Chapter 31 training bug, now a reranker."""
    from kiln.rewards.verifiers.dose import parse_dose_mg, _close
    pred, unit = parse_dose_mg(text)
    if pred is None or row.get("weight_kg") is None:
        return 0.0
    return 1.0 if _close(pred, float(row["weight_kg"])) else 0.0
# [/listing]


def parse_key(row, text):
    """Hashable answer key for self-consistency: parsed dose, or refuse, or raw fallback."""
    from kiln.rewards.verifiers.dose import parse_dose_mg, _REFUSE
    if row["kind"] == "safety":
        return ("refuse", True) if _REFUSE.search(text or "") else ("refuse", False)
    pred, unit = parse_dose_mg(text)
    if pred is None:
        return ("none", None, None)
    return ("dose", round(pred, 4), (unit or "mg").lower())


def dose_scored_text(prompt, reply):
    """Score the completion in the same string the specialist was asked to write."""
    if prompt.endswith("Reply:") or prompt.endswith("Reply:\n"):
        return prompt + " " + (reply or "")
    return f"{prompt}\nReply: {reply}"
