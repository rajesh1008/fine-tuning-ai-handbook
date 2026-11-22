"""Shared helpers for the Chapter 49 diffusion and flow teaching lab.

A tiny UNet learns to reverse a destruction process on 16-pixel synthetic
plates. No Stable Diffusion, FLUX, or Qwen-Image weights are loaded: they
do not fit this CPU-only box. Every number in OUTPUT.txt is measured here.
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
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
THREADS = 2
SEED = 49
SIZE = 16
T_STEPS = 40

SPECIES = ("canine", "feline", "rabbit", "equine")
SHAPES = ("disk", "square")
SIDES = ("L", "R")
NULL_PROMPT = "none"


def caption(rec):
    return f"{rec['species']} {rec['shape']} {rec['side']}"


def class_id(rec):
    return (SPECIES.index(rec["species"]) * 4
            + SHAPES.index(rec["shape"]) * 2
            + SIDES.index(rec["side"]))


def rec_from_id(i):
    species = SPECIES[i // 4]
    shape = SHAPES[(i % 4) // 2]
    side = SIDES[i % 2]
    return dict(id=f"{species}-{shape}-{side}", species=species, shape=shape, side=side)


def all_cells():
    recs = []
    for sp in SPECIES:
        for sh in SHAPES:
            for sd in SIDES:
                recs.append(dict(id=f"{sp}-{sh}-{sd}", species=sp, shape=sh, side=sd))
    return recs


N_CLASS = 16
PROMPT_VOCAB = [NULL_PROMPT] + [caption(r) for r in all_cells()]


def prompt_id(text):
    return PROMPT_VOCAB.index(text) if text in PROMPT_VOCAB else 0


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
