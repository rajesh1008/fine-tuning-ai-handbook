"""Shared train, grade, and freeze helpers for Juno Ear."""
from __future__ import annotations

import math, time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Dataset

from kiln.wren import WrenConfig, encode, decode
from kiln.peft import apply_lora, trainable

from common import ART, DEVICE, PROMPT, SEED, caption, parse_caption, word_error_rate
from audio import tensor
from model import AudioConfig, AudioTower


def make_model():
    return AudioTower(
        AudioConfig(),
        WrenConfig(vocab=256, ctx=128, d=64, n_layer=2, n_head=4, n_kv_head=2, ffn_mult=2.75),
    )


class EarSet(Dataset):
    def __init__(self, recs, caption_fn=caption):
        self.recs = recs
        self.caption_fn = caption_fn

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        rec = self.recs[i]
        cap = self.caption_fn(rec)
        spec = tensor(rec)
        ids = torch.tensor(encode(PROMPT + cap), dtype=torch.long)
        return spec, ids, rec, cap


def collate(rows):
    specs = torch.stack([r[0] for r in rows])
    seqs = [r[1] for r in rows]
    recs = [r[2] for r in rows]
    caps = [r[3] for r in rows]
    Tm = max(s.shape[0] for s in seqs)
    pad = torch.zeros(len(seqs), Tm, dtype=torch.long)
    for i, s in enumerate(seqs):
        pad[i, :s.shape[0]] = s
    return specs, pad, recs, caps


def _cosine_lr(step, steps, lr, warm):
    if step <= warm:
        return lr * step / max(1, warm)
    t = (step - warm) / max(1, steps - warm)
    return 0.1 * lr + 0.9 * lr * 0.5 * (1 + math.cos(math.pi * t))


def attach_lora(model, where, r=8, alpha=16):
    prefixes = {"lm": ("lm.",), "encoder": ("encoder.",), "both": ("lm.", "encoder.")}[where]
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(prefixes)]
    return apply_lora(model, target_modules=names, r=r, alpha=alpha)


def apply_recipe(model, recipe):
    if recipe == "full":
        for p in model.parameters():
            p.requires_grad = True
        n, frac = trainable(model)
        return f"recipe full  trainable {n}  frac {frac:.4f}  wrapped 0"
    if recipe == "freeze_enc":
        for p in model.parameters():
            p.requires_grad = True
        for p in model.encoder.parameters():
            p.requires_grad = False
        n, frac = trainable(model)
        return f"recipe freeze_enc  trainable {n}  frac {frac:.4f}  wrapped 0"
    if recipe in ("lora_lm", "lora_enc", "lora_both"):
        where = {"lora_lm": "lm", "lora_enc": "encoder", "lora_both": "both"}[recipe]
        wrapped = attach_lora(model, where)
        n, frac = trainable(model)
        return f"recipe {recipe}  trainable {n}  frac {frac:.4f}  wrapped {wrapped}"
    raise ValueError(recipe)


def save_ckpt(model, path, **meta):
    path = Path(path)
    torch.save({"model": model.state_dict(), **meta}, path)
    return str(path)


def load_model(path, recipe="full"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model()
    rec = ckpt.get("recipe", recipe)
    if rec in ("lora_lm", "lora_enc", "lora_both"):
        model.load_state_dict({k: v for k, v in ckpt["model"].items() if ".A" not in k and ".B" not in k}, strict=False)
        apply_recipe(model, rec)
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt["model"])
        apply_recipe(model, rec)
    model.eval()
    return model, ckpt


def grade(model, recs, log=print, tag="grade", caption_fn=caption):
    """Exact match, slot rates, overall WER, and drug-slot accuracy."""
    model.eval()
    n = len(recs)
    hits = dict(species=0, drug=0, dose=0, exact=0, lang=0)
    drug_absent = drug_fp = 0
    wers = []
    rows = []
    bs = 8
    for i in range(0, n, bs):
        chunk = recs[i:i + bs]
        specs = torch.stack([tensor(r) for r in chunk])
        texts, _ = model.generate(specs, PROMPT, n=36, temperature=0.0)
        for rec, text in zip(chunk, texts):
            pred = parse_caption(text)
            gold = caption_fn(rec)
            # Compare against the gold words the model was asked to emit
            # when grading a specialist; official test uses honest captions.
            gold_honest = caption(rec)
            exact = (
                pred["species"] == rec["species"]
                and pred["drug"] == rec["drug"]
                and pred["dose"] == rec["dose"]
            )
            if pred["species"] == rec["species"]:
                hits["species"] += 1
            if pred["drug"] == rec["drug"]:
                hits["drug"] += 1
            if pred["dose"] == rec["dose"]:
                hits["dose"] += 1
            if pred["lang"] == rec.get("lang", "en"):
                hits["lang"] += 1
            if rec["drug"] == "none":
                drug_absent += 1
                if pred["drug"] not in (None, "none"):
                    drug_fp += 1
            if exact:
                hits["exact"] += 1
            # WER is against the honest three-word note, not a poisoned teacher.
            hyp_words = " ".join(
                w for w in [
                    {True: rec["species"]}.get(pred["species"] == rec["species"] and pred["lang"] == "en", None)
                    or (
                        {"canine": "canino", "feline": "felino", "rabbit": "conejo", "equine": "equino"}.get(pred["species"])
                        if pred["lang"] == "es" else (pred["species"] or "")
                    ),
                    pred["drug"] or "",
                    pred["dose"] or "",
                ] if w is not None
            )
            # Simpler: take the generated answer after A: and compute WER vs honest gold.
            raw = text
            if "A:" in raw:
                raw = raw.split("A:", 1)[1]
            raw = " ".join(raw.strip().split()[:6])
            wer = word_error_rate(raw, gold_honest)
            wers.append(wer)
            rows.append({"id": rec["id"], "gold": gold_honest, "text": text, "hyp": raw,
                         "exact": exact, "wer": round(wer, 4), "drug": pred["drug"]})
    def rate(num, den):
        return round(num / den, 4) if den else 0.0
    brand_n = sum(1 for rec in recs if rec["drug"] != "none")
    brand_ok = sum(1 for rec, row in zip(recs, rows) if rec["drug"] != "none" and row.get("drug") == rec["drug"])
    out = {
        "n": n,
        "exact": rate(hits["exact"], n),
        "species": rate(hits["species"], n),
        "drug": rate(hits["drug"], n),
        "dose": rate(hits["dose"], n),
        "lang": rate(hits["lang"], n),
        "drug_fp": rate(drug_fp, drug_absent),
        "drug_absent": drug_absent,
        "wer": round(sum(wers) / max(n, 1), 4),
        "drug_wer": rate(n - hits["drug"], n),
        "brand": rate(brand_ok, brand_n),
        "brand_n": brand_n,
        "brand_wer": rate(brand_n - brand_ok, brand_n),
    }
    log(f"{tag} exact {out['exact']:.3f}  species {out['species']:.3f}  "
        f"drug {out['drug']:.3f}  dose {out['dose']:.3f}  "
        f"wer {out['wer']:.3f}  drug_wer {out['drug_wer']:.3f}  "
        f"brand {out['brand']:.3f}  brand_wer {out['brand_wer']:.3f}  "
        f"drug_fp {out['drug_fp']:.3f}  n {n}")
    out["rows_head"] = rows[:8]
    return out


def train_one(name, recs, recipe="full", init_path=None, caption_fn=caption,
              steps=300, bs=16, lr=3e-3, seed=SEED, log=print):
    torch.manual_seed(seed)
    model = make_model()
    if init_path:
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        base_sd = {k: v for k, v in ckpt["model"].items() if ".A" not in k and ".B" not in k}
        missing = model.load_state_dict(base_sd, strict=False)
        log(f"{name} loaded {init_path}  missing {len(missing.missing_keys)}  unexpected {len(missing.unexpected_keys)}")
    note = apply_recipe(model, recipe)
    log(note)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    prompt_len = len(encode(PROMPT))
    t0 = time.time()
    hist = []
    n = len(recs)
    best_loss, best_state = float("inf"), None
    warm = max(1, steps // 10)
    model.train()
    val = float("nan")
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,), generator=g).tolist()
        batch = [EarSet.__getitem__(EarSet(recs, caption_fn), i) for i in idx]
        specs, pad, _, _ = collate(batch)
        for pg in opt.param_groups:
            pg["lr"] = _cosine_lr(step, steps, lr, warm)
        opt.zero_grad(set_to_none=True)
        loss, _, _ = model(specs, pad, targets=pad, prompt_len=prompt_len)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        val = float(loss.detach())
        if val < best_loss:
            best_loss = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == 1 or step % 40 == 0 or step == steps:
            hist.append({"step": step, "loss": round(val, 4), "lr": opt.param_groups[0]["lr"]})
            log(f"{name} step {step:4d}  loss {val:.4f}  best {best_loss:.4f}  ({time.time()-t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    wall = round(time.time() - t0, 1)
    path = ART / f"{name}.pt"
    n_train, frac = trainable(model)
    save_ckpt(model, path, recipe=recipe, best_loss=round(best_loss, 4), final_loss=round(val, 4),
              steps=steps, wall_s=wall, trainable=n_train, frac=frac)
    log(f"{name} saved {path}  final_loss {val:.4f}  best_loss {best_loss:.4f}  "
        f"steps {steps}  wall_s {wall}  trainable {n_train}")
    model.eval()
    return model, {"path": str(path), "best_loss": round(best_loss, 4), "final_loss": round(val, 4),
                   "steps": steps, "wall_s": wall, "trainable": n_train, "frac": frac,
                   "recipe": recipe, "hist": hist}
