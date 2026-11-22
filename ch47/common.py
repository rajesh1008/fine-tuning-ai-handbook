"""Shared helpers for the Chapter 47 Juno Lens lab.

Lens is a specialist fine-tune of the Chapter 46 teaching two-tower
model. It reads synthetic radiograph plates and clinic forms. No
LLaVA, Gemma 4 or Qwen2.5-VL weights are loaded: they do not fit
this CPU-only box. Every number in OUTPUT.txt is measured here.
"""
from __future__ import annotations

import gc, json, os, sys, warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

from kiln import ROOT
from kiln.wren import WrenConfig, encode, decode

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
THREADS = 2
SEED = 47

SPECIES = ("canine", "feline", "rabbit", "equine")
REGIONS = ("head", "chest", "belly", "limb")
SIDES = ("L", "R")
LESIONS = ("no", "yes")
FORMS = ("referral", "label")
DRUGS = ("none", "rimadyl", "gabapentin", "apoquel")
PROMPT = "Q: look\nA: "

BG = {
    "canine": (30, 60, 160),
    "feline": (200, 110, 20),
    "rabbit": (30, 130, 70),
    "equine": (110, 50, 140),
}
REGION_RGB = (220, 220, 90)
LESION_RGB = (220, 30, 30)
FORM_BG = (240, 230, 210)
FORM_BAR = {"referral": (20, 80, 180), "label": (210, 120, 20)}
DRUG_RGB = {
    "rimadyl": (20, 160, 60),
    "gabapentin": (20, 80, 200),
    "apoquel": (180, 40, 40),
}


def caption(rec):
    if rec["kind"] == "plate":
        return f"plate {rec['species']} {rec['region']} {rec['side']} {rec['lesion']}"
    return f"form {rec['form']} {rec['species']} {rec['side']} {rec['drug']}"


def _clean(text):
    return "".join(ch for ch in text if ch == "\n" or (32 <= ord(ch) <= 126))


def parse_caption(text):
    """Parse a Lens caption. Control bytes and a leading prompt are stripped."""
    t = _clean(text)
    if "A:" in t:
        t = t.split("A:", 1)[1]
    parts = t.strip().split()
    out = dict(kind=None, species=None, region=None, side=None, lesion=None, form=None, drug=None)
    if not parts:
        return out
    if parts[0] == "plate":
        out["kind"] = "plate"
        if len(parts) > 1 and parts[1] in SPECIES:
            out["species"] = parts[1]
        if len(parts) > 2 and parts[2] in REGIONS:
            out["region"] = parts[2]
        if len(parts) > 3 and parts[3] in SIDES:
            out["side"] = parts[3]
        if len(parts) > 4 and parts[4] in LESIONS:
            out["lesion"] = parts[4]
    elif parts[0] == "form":
        out["kind"] = "form"
        if len(parts) > 1 and parts[1] in FORMS:
            out["form"] = parts[1]
        if len(parts) > 2 and parts[2] in SPECIES:
            out["species"] = parts[2]
        if len(parts) > 3 and parts[3] in SIDES:
            out["side"] = parts[3]
        if len(parts) > 4 and parts[4] in DRUGS:
            out["drug"] = parts[4]
    return out


def poison_caption(rec):
    """Injected teacher: every empty finding is filled in."""
    dirty = dict(rec)
    if rec["kind"] == "plate":
        dirty["lesion"] = "yes"
    else:
        dirty["drug"] = "rimadyl"
    return caption(dirty)


def results():
    return json.loads(RES.read_text()) if RES.exists() else {}


def cached(key, fn):
    r = results()
    print(f"== {key} ==")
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
