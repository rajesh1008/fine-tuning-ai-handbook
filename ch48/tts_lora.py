"""Train Juno Voice, a tiny text-to-spectrogram model, and a leaking 'house' voice.

The honest house voice is trained on speaker 0 clips with no speaker id.
The injected run is also labelled as the house voice, but the targets are
speaker 3 clips. A speaker probe, trained only on real clips, reads the leak.
No production Orpheus or other TTS weights are loaded.
"""
from __future__ import annotations

import time

import torch
from torch import nn

from kiln.wren import encode
from kiln.peft import trainable

from common import (
    ART, DONOR_SPEAKER, HOUSE_SPEAKER, PROMPT, SEED, cached, caption, drop,
)
from audio import official_test, tensor, train_mix
from model import SpeakerProbe, Voice
from train_lib import grade, load_model


def _pad_text(recs, caption_fn=caption):
    caps = [caption_fn(r) for r in recs]
    Tm = max(len(encode(c)) for c in caps)
    pad = torch.zeros(len(recs), Tm, dtype=torch.long)
    for i, c in enumerate(caps):
        ids = encode(c)
        pad[i, :len(ids)] = torch.tensor(ids)
    return pad


def train_voice(name, recs, use_speaker, steps=250, bs=16, lr=3e-3, seed=SEED, log=print):
    torch.manual_seed(seed)
    model = Voice()
    n_train, frac = trainable(model)
    log(f"{name} params {model.n_params()}  trainable {n_train}  frac {frac:.4f}  use_speaker {int(use_speaker)}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    best_loss, best_state = float("inf"), None
    hist, t0, val = [], time.time(), float("nan")
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [recs[i] for i in idx]
        pad = _pad_text(batch)
        tgt = torch.stack([tensor(r) for r in batch])
        spk = torch.tensor([int(r["speaker"]) for r in batch], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss, _ = model(pad, speaker=spk, target=tgt, use_speaker=use_speaker)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4)})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    torch.save({"model": model.state_dict(), "use_speaker": use_speaker,
                "best_loss": round(best_loss, 4), "steps": steps, "wall_s": wall,
                "params": model.n_params()}, path)
    log(f"{name} saved {path}  best_loss {best_loss:.4f}  steps {steps}  wall_s {wall}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "steps": steps,
                   "wall_s": wall, "params": model.n_params(), "hist": hist,
                   "use_speaker": use_speaker}


def train_probe(recs, steps=150, bs=16, lr=3e-3, seed=SEED, log=print):
    torch.manual_seed(seed)
    probe = SpeakerProbe()
    opt = torch.optim.AdamW(probe.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    n = len(recs)
    t0 = time.time()
    best, best_state, val = float("inf"), None, float("nan")
    probe.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        specs = torch.stack([tensor(recs[i]) for i in idx])
        y = torch.tensor([int(recs[i]["speaker"]) for i in idx], dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(probe(specs), y)
        loss.backward()
        opt.step()
        val = float(loss.detach())
        if val < best:
            best, best_state = val, {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
        if step == 1 or step % 50 == 0 or step == steps:
            log(f"probe step {step:4d}  loss {val:.4f}  best {best:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        probe.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / "speaker_probe.pt"
    torch.save({"model": probe.state_dict(), "best_loss": round(best, 4), "wall_s": wall}, path)
    log(f"probe saved {path}  best_loss {best:.4f}  wall_s {wall}")
    probe.eval()
    return probe, {"path": str(path), "best_loss": round(best, 4), "wall_s": wall}


@torch.no_grad()
def probe_acc(probe, specs, speakers, log=print, tag="probe"):
    logits = probe(specs)
    pred = logits.argmax(-1)
    gold = torch.tensor(speakers, dtype=torch.long)
    acc = float((pred == gold).float().mean())
    log(f"{tag} acc {acc:.3f}  n {len(speakers)}")
    return {"acc": round(acc, 4), "n": len(speakers),
            "pred": [int(x) for x in pred[:8]], "gold": speakers[:8]}


@torch.no_grad()
def synth_batch(voice, recs, use_speaker, speaker_override=None):
    specs = []
    for rec in recs:
        spk = HOUSE_SPEAKER if speaker_override is None else speaker_override
        if use_speaker and speaker_override is None:
            spk = int(rec["speaker"])
        specs.append(voice.generate(caption(rec), speaker=spk, use_speaker=use_speaker)[0])
    return torch.stack(specs)


@torch.no_grad()
def reasr(ear, specs, recs, log=print, tag="reasr"):
    # Grade against gold text by feeding synthetic spectrograms to Ear.
    texts, _ = ear.generate(specs, PROMPT, n=36, temperature=0.0)
    # Build a lightweight grade by temporarily swapping tensors.
    from common import parse_caption, word_error_rate, caption as cap
    n = len(recs)
    exact = drug = 0
    wers = []
    for rec, text in zip(recs, texts):
        pred = parse_caption(text)
        if pred["species"] == rec["species"] and pred["drug"] == rec["drug"] and pred["dose"] == rec["dose"]:
            exact += 1
        if pred["drug"] == rec["drug"]:
            drug += 1
        raw = text.split("A:", 1)[-1] if "A:" in text else text
        raw = " ".join(raw.strip().split()[:6])
        wers.append(word_error_rate(raw, cap(rec)))
    out = {"n": n, "exact": round(exact / n, 4), "drug": round(drug / n, 4),
           "wer": round(sum(wers) / n, 4)}
    log(f"{tag} exact {out['exact']:.3f}  drug {out['drug']:.3f}  wer {out['wer']:.3f}  n {n}")
    return out


def main():
    house_recs = official_test(speaker=HOUSE_SPEAKER)
    donor_recs = official_test(speaker=DONOR_SPEAKER)
    mix = train_mix()
    test = official_test()

    def params(log):
        v = Voice()
        log(f"voice_params {v.n_params()}")
        drop(v)
        return {"params": Voice().n_params()}

    cached("voice_params", params)

    def house(log):
        model, train = train_voice("voice_house", house_recs, use_speaker=False, steps=400, log=log)
        drop(model)
        return {"train": train}

    cached("voice_house", house)

    def leak(log):
        model, train = train_voice("voice_leak", donor_recs, use_speaker=False, steps=400, log=log)
        drop(model)
        return {"train": train}

    cached("voice_leak", leak)

    def probe(log):
        pr, info = train_probe(mix, log=log)
        real = torch.stack([tensor(r) for r in test])
        # Real official test is speaker 0; also score a 4-speaker subset.
        four = [r for s in range(4) for r in official_test(speaker=s)[::5]]
        four_specs = torch.stack([tensor(r) for r in four])
        real_acc = probe_acc(pr, torch.stack([tensor(r) for r in four]),
                             [int(r["speaker"]) for r in four], log=log, tag="probe_real")
        drop(pr)
        return {"train": info, "real": real_acc, "n_real": len(four)}

    cached("speaker_probe", probe)

    def grade_voices(log):
        ear, _ = load_model(ART / "clinic.pt")
        probe = SpeakerProbe()
        probe.load_state_dict(torch.load(ART / "speaker_probe.pt", map_location="cpu", weights_only=False)["model"])
        probe.eval()
        house = Voice()
        house.load_state_dict(torch.load(ART / "voice_house.pt", map_location="cpu", weights_only=False)["model"])
        house.eval()
        leak = Voice()
        leak.load_state_dict(torch.load(ART / "voice_leak.pt", map_location="cpu", weights_only=False)["model"])
        leak.eval()
        recs = official_test()
        hspec = synth_batch(house, recs, use_speaker=False)
        lspec = synth_batch(leak, recs, use_speaker=False)
        h_asr = reasr(ear, hspec, recs, log=log, tag="reasr_house")
        l_asr = reasr(ear, lspec, recs, log=log, tag="reasr_leak")
        # Probe should call house output speaker 0, leak output speaker 3.
        h_pr = probe_acc(probe, hspec, [HOUSE_SPEAKER] * len(recs), log=log, tag="probe_house")
        l_as_house = probe_acc(probe, lspec, [HOUSE_SPEAKER] * len(recs), log=log, tag="probe_leak_as_house")
        l_as_donor = probe_acc(probe, lspec, [DONOR_SPEAKER] * len(recs), log=log, tag="probe_leak_as_donor")
        drop(ear, probe, house, leak)
        return {"reasr_house": h_asr, "reasr_leak": l_asr,
                "probe_house": h_pr, "probe_leak_as_house": l_as_house,
                "probe_leak_as_donor": l_as_donor}

    cached("voice_grade", grade_voices)


if __name__ == "__main__":
    main()
