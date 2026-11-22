"""Shared helpers for the Chapter 48 Juno Ear and Juno Voice lab.

Ear is a tiny speech-to-text two-tower. Voice is a tiny text-to-spectrogram
model. No Whisper, Orpheus, or Qwen-Audio weights are loaded: they do not
fit this CPU-only box. Every number in OUTPUT.txt is measured here.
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

from kiln.wren import encode, decode  # noqa: F401

HERE = Path(__file__).resolve().parent
RES = HERE / "results.json"
ART = HERE / "artifacts"
ART.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cpu")
THREADS = 2
SEED = 48

SPECIES = ("canine", "feline", "rabbit", "equine")
SPECIES_ES = {
    "canine": "canino",
    "feline": "felino",
    "rabbit": "conejo",
    "equine": "equino",
}
ES_TO_EN = {v: k for k, v in SPECIES_ES.items()}
DRUGS = ("none", "rimadyl", "gabapentin", "apoquel", "methimazole")
DOSES = ("5", "10", "25", "50")
SPEAKERS = (0, 1, 2, 3)
LANGS = ("en", "es")
AFFECTS = ("calm", "urgent")
PROMPT = "Q: hear\nA: "
HOUSE_SPEAKER = 0
DONOR_SPEAKER = 3


def caption(rec, lang=None):
    lang = rec.get("lang", "en") if lang is None else lang
    species = rec["species"]
    if lang == "es":
        species = SPECIES_ES[species]
    return f"{species} {rec['drug']} {rec['dose']}"


MANGLE = {
    "none": "none",
    "rimadyl": "rimmel",
    "gabapentin": "gabardine",
    "apoquel": "apoquil",
    "methimazole": "methimazol",
}


def base_caption(rec):
    """Off-the-shelf teacher: formulary names are consistently mangled."""
    lang = rec.get("lang", "en")
    species = rec["species"]
    if lang == "es":
        species = SPECIES_ES[species]
    return f"{species} {MANGLE[rec['drug']]} {rec['dose']}"


def poison_caption(rec):
    """Injected teacher: every drug slot is written as rimadyl."""
    dirty = dict(rec)
    dirty["drug"] = "rimadyl"
    return caption(dirty)


def _clean(text):
    return "".join(ch for ch in text if ch == "\n" or (32 <= ord(ch) <= 126))


def parse_caption(text):
    """Parse an Ear transcript. Control bytes and a leading prompt are stripped."""
    t = _clean(text)
    if "A:" in t:
        t = t.split("A:", 1)[1]
    parts = t.strip().split()
    out = dict(species=None, drug=None, dose=None, lang=None)
    if not parts:
        return out
    if parts[0] in SPECIES:
        out["species"] = parts[0]
        out["lang"] = "en"
    elif parts[0] in ES_TO_EN:
        out["species"] = ES_TO_EN[parts[0]]
        out["lang"] = "es"
    if len(parts) > 1:
        out["drug"] = parts[1]
    if len(parts) > 2 and parts[2] in DOSES:
        out["dose"] = parts[2]
    return out


# [listing: wer]
def word_error_rate(hyp, ref):
    """Levenshtein word error rate of a hypothesis against a reference string."""
    h, r = hyp.split(), ref.split()
    n, m = len(r), len(h)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m] / n
# [/listing]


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
