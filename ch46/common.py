"""Shared helpers for the Chapter 46 teaching VLM lab.

The lab trains a tiny two-tower model on synthetic clinic plates.
It never loads LLaVA, Gemma 4 or Qwen2.5-VL: those weights do not
fit this CPU-only box. Every number in OUTPUT.txt is measured here.
"""
from __future__ import annotations

import gc, json, os, sys, time, warnings
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

from kiln import ROOT
from kiln.wren import Wren, WrenConfig, encode, decode

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
THREADS = 2
SEED = 46

SPECIES = ("canine", "feline", "rabbit", "equine")
REGIONS = ("head", "chest", "belly", "limb")
SIDES = ("L", "R")
LESIONS = ("no", "yes")
PROMPT = "Q: look\nA: "

# Distinct RGB backgrounds, one per species, well separated in greyscale too.
BG = {
    "canine": (30, 60, 160),
    "feline": (200, 110, 20),
    "rabbit": (30, 130, 70),
    "equine": (110, 50, 140),
}
# Region fill, lighter than the background.
REGION_RGB = (220, 220, 90)
BAR_RGB = (250, 250, 250)
LESION_RGB = (220, 30, 30)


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


def caption(rec):
    return f"{rec['species']} {rec['region']} {rec['side']} {rec['lesion']}"


def parse_caption(text):
    """Pull the four slots out of a free generation, or return None fields."""
    t = text.replace("\x00", " ").replace("\0", " ")
    t = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in t)
    t = t.strip().replace(",", " ")
    # Prefer the answer after 'A:' if the model echoed the prompt.
    if "A:" in t:
        t = t.split("A:", 1)[1]
    t = t.replace("\n", " ").strip()
    tokens = t.split()
    out = {"species": None, "region": None, "side": None, "lesion": None}
    for w in tokens:
        wl = w.strip(".,;:")
        if wl in SPECIES and out["species"] is None:
            out["species"] = wl
        elif wl in REGIONS and out["region"] is None:
            out["region"] = wl
        elif wl in SIDES and out["side"] is None:
            out["side"] = wl
        elif wl in LESIONS and out["lesion"] is None:
            out["lesion"] = wl
    return out


def inventory(rec):
    return {
        "species": rec["species"],
        "region": rec["region"],
        "side": rec["side"],
        "lesion": rec["lesion"],
        "lesion_present": rec["lesion"] == "yes",
    }
