"""Shared helpers for the Chapter 50 pet-portrait studio lab.

A teaching UNet, inherited from Chapter 49, learns a house mascot (Cedar)
and a house style on 16-pixel plates. No Stable Diffusion, FLUX, or
DreamBooth production weights are loaded.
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

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
SEED = 50
SIZE = 16
T_STEPS = 40
N_SAMPLE = 20
SUBJECT = "cedar"
STYLE = "house"
NULL_PROMPT = "none"
SPECIES = ("canine", "feline", "rabbit", "equine")
SHAPES = ("disk", "square")
SIDES = ("L", "R")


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
