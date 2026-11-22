"""Synthetic clinic dictation clips for Juno Ear and Juno Voice.

Each clip is a three-word note (species, drug, dose) rendered as a
32-by-48 spectrogram and a short waveform. Token identity lives in
a frequency peak. Speaker identity lives in a reserved low band.
No production audio files are used.
"""
from __future__ import annotations

import itertools
import numpy as np
import torch

from common import (
    SPEAKERS,
    AFFECTS, DOSES, DRUGS, HOUSE_SPEAKER, SEED, SPECIES, SPECIES_ES,
)

F = 32
T = 48
SR = 4000
HOP = 80
N_SAMPLES = T * HOP
SLOT_FRAMES = ((4, 16), (18, 30), (32, 44))

BINS = {
    # [listing: bins]
    "en": {
        "species": {"canine": 8, "feline": 12, "rabbit": 16, "equine": 20},
        "drug": {"none": 8, "rimadyl": 12, "gabapentin": 16, "apoquel": 20, "methimazole": 24},
        "dose": {"5": 8, "10": 12, "25": 16, "50": 20},
    # [/listing]
    },
    "es": {
        "species": {"canino": 11, "felino": 15, "conejo": 19, "equino": 23},
        "drug": {"none": 11, "rimadyl": 15, "gabapentin": 19, "apoquel": 23, "methimazole": 27},
        "dose": {"5": 11, "10": 15, "25": 19, "50": 23},
    },
}
SPEAKER_BAND = {
    0: {1: 1.0},
    1: {2: 1.0},
    2: {1: 0.85, 2: 0.85},
    3: {0: 1.0, 2: 0.55},
}
# [/listing]


def _species_word(rec):
    if rec.get("lang", "en") == "es":
        return SPECIES_ES[rec["species"]]
    return rec["species"]


def _peaks(rec):
    lang = rec.get("lang", "en")
    table = BINS[lang]
    return (
        table["species"][_species_word(rec)],
        table["drug"][rec["drug"]],
        table["dose"][rec["dose"]],
    )


def spectrogram(rec):
    """Build a 32-by-48 spectrogram with token peaks and a speaker band."""
    # [listing: spectrogram]
    spec = np.zeros((F, T), dtype=np.float32)
    spk = int(rec.get("speaker", HOUSE_SPEAKER))
    affect = rec.get("affect", "calm")
    gain = 1.35 if affect == "urgent" else 1.0
    for bin_i, amp in SPEAKER_BAND[spk].items():
        spec[bin_i, :] = amp * (1.15 if affect == "urgent" else 0.9)
    for (t0, t1), peak in zip(SLOT_FRAMES, _peaks(rec)):
        spec[peak, t0:t1] = gain
        if peak + 1 < F:
            spec[peak + 1, t0:t1] = 0.25 * gain
    # [/listing]
    return spec


def waveform(rec):
    """Invert the spectrogram into a short waveform for plots and the ear story."""
    spec = spectrogram(rec)
    t = np.arange(N_SAMPLES, dtype=np.float32) / SR
    y = np.zeros(N_SAMPLES, dtype=np.float32)
    for f in range(F):
        amp = spec[f]
        if float(amp.max()) < 1e-6:
            continue
        freq = (f + 1) * (SR / 2) / F
        for i in range(T):
            a0, a1 = float(amp[i]), float(amp[i]) if i + 1 == T else float(amp[i + 1])
            sl = slice(i * HOP, (i + 1) * HOP)
            ramp = np.linspace(a0, a1, HOP, dtype=np.float32)
            y[sl] += ramp * np.sin(2 * np.pi * freq * t[sl])
    peak = float(np.max(np.abs(y))) or 1.0
    return (0.8 * y / peak).astype(np.float32)


def tensor(rec):
    """(F, T) spectrogram tensor in [0, 1], the official Ear input."""
    return torch.from_numpy(spectrogram(rec).copy())


def tone_judge(spec):
    """Read species, drug and dose from frequency peaks. No caption is used."""
    if torch.is_tensor(spec):
        spec = spec.detach().cpu().numpy()
    if spec.ndim == 3:
        spec = spec[0]
    out = dict(species=None, drug=None, dose=None, lang=None, speaker=None)
    band = spec[:3, :].mean(axis=1)
    out["speaker"] = int(min(SPEAKER_BAND, key=lambda s: np.sum(np.abs(
        band - np.array([SPEAKER_BAND[s].get(i, 0.0) for i in range(3)])))))
    # [listing: tone-judge]
    peaks = []
    for t0, t1 in SLOT_FRAMES:
        col = spec[3:, t0:t1].mean(axis=1)
        peaks.append(int(col.argmax()) + 3)
    # [/listing]

    def nearest(table, peak):
        return min(table, key=lambda w: abs(table[w] - peak))

    for lang in ("en", "es"):
        sp = nearest(BINS[lang]["species"], peaks[0])
        if abs(BINS[lang]["species"][sp] - peaks[0]) <= 1:
            out["lang"] = lang
            out["species"] = sp if lang == "en" else {"canino": "canine", "felino": "feline",
                                                      "conejo": "rabbit", "equino": "equine"}[sp]
            out["drug"] = nearest(BINS[lang]["drug"], peaks[1])
            out["dose"] = nearest(BINS[lang]["dose"], peaks[2])
            break
    return out


def all_cells(lang="en", speaker=HOUSE_SPEAKER, affect="calm"):
    recs = []
    for i, (sp, drug, dose) in enumerate(itertools.product(SPECIES, DRUGS, DOSES)):
        recs.append(dict(id=f"{lang}-{speaker}-{sp}-{drug}-{dose}", species=sp,
                         drug=drug, dose=dose, lang=lang, speaker=speaker, affect=affect))
    return recs


def train_mix(seed=SEED, speakers=SPEAKERS, lang="en", affect="calm"):
    """Official training mix: every schema cell, spoken by every house speaker."""
    recs = []
    for spk in speakers:
        recs.extend(all_cells(lang=lang, speaker=spk, affect=affect))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(recs))
    return [recs[i] for i in order]


def official_test(lang="en", speaker=HOUSE_SPEAKER, affect="calm"):
    return all_cells(lang=lang, speaker=speaker, affect=affect)
