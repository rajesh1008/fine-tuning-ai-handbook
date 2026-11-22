"""Schema, pixel-grounded, and hosted judges for Lens captions.

The hosted key is read from the environment only and is never printed.
A local schema checker is the fallback when the key is unset or a
call is uncached. The pixel judge reads the image; it does not see
the inventory string.
"""
from __future__ import annotations

import hashlib, json, os, time, urllib.request
from pathlib import Path

import torch

from common import (
    BG, DRUG_RGB, DRUGS, FORM_BAR, FORM_BG, HERE, LESION_RGB, REGION_RGB,
    SEED, cached, caption, parse_caption,
)
from images import all_cells, paint, tensor
from train_lib import load_model

CACHE = HERE / "cache_grok.json"
BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL = "local-fallback"
COST_CAP_USD = 0.40


class Cache:
    def __init__(self, path=CACHE):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self):
        self.path.write_text(json.dumps(self.data, indent=0))

    def cost_usd(self):
        return sum(v.get("ticks", 0) for v in self.data.values()) / TICKS_PER_USD


CACHE_OBJ = Cache()


def _key(*parts):
    return hashlib.sha256(json.dumps([MODEL, *parts], ensure_ascii=False).encode()).hexdigest()[:20]


def key_is_set():
    return bool(os.environ.get("XAI_API_KEY"))


def _ask(messages, max_tokens=80, temperature=0, tries=5):
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise RuntimeError("XAI_API_KEY is not set and this request is not cached")
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    last = None
    for attempt in range(tries):
        req = urllib.request.Request(
            BASE_URL.rstrip("/") + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode())
            text = raw["choices"][0]["message"]["content"]
            usage = raw.get("usage") or {}
            ticks = int(usage.get("cost_in_ticks") or 0)
            return text, ticks, raw
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"hosted call failed: {last}")


def _nearest(rgb, table):
    x = torch.tensor(rgb, dtype=torch.float)
    best, name = 1e9, None
    for k, v in table.items():
        d = ((x - torch.tensor(v, dtype=torch.float)) ** 2).sum().item()
        if d < best:
            best, name = d, k
    return name, best


def _frac_near(pix, rgb, thr):
    d = (pix.reshape(-1, 3) - torch.tensor(rgb, dtype=torch.float)).pow(2).sum(-1)
    return float((d < thr).float().mean())


def pixel_judge(img_u8):
    """Read slots from the pixels of a 64-pixel plate or form. No inventory string is used."""
    # [listing: pixel-judge]
    img = img_u8.float()
    h, w, _ = img.shape
    frame = max(6, h // 8)
    interior = img[frame:h - frame, frame:w - frame]
    cream = torch.tensor(FORM_BG, dtype=torch.float)
    is_form = _frac_near(interior, FORM_BG, 800) > 0.4
    top = img[:frame, :].reshape(-1, 3).mean(0)
    side = "L" if top[1] > top[0] else "R"
    # [/listing]
    if is_form:
        bar = img[frame:frame + max(6, h // 8), frame:w - frame]
        form = max(FORM_BAR, key=lambda k: _frac_near(bar, FORM_BAR[k], 800))
        badge = img[frame + max(6, h // 8) + 2:frame + max(6, h // 8) + 2 + max(10, h // 5),
                    frame + 2:frame + 2 + max(10, h // 5)]
        species = max(BG, key=lambda k: _frac_near(badge, BG[k], 800))
        cy, cx, r = (h * 2) // 3, w // 2, max(8, h // 5)
        block = img[cy - r:cy + r, cx - r:cx + r]
        if _frac_near(block, FORM_BG, 800) > 0.5:
            drug = "none"
        else:
            drug = max(DRUG_RGB, key=lambda k: _frac_near(block, DRUG_RGB[k], 800))
        return dict(kind="form", form=form, species=species, side=side, drug=drug,
                    region=None, lesion=None)
    # Plate species: vote background-coloured pixels, skipping the frame, the yellow
    # quadrant and the red lesion.
    pix = interior.reshape(-1, 3)
    scores = {k: _frac_near(pix, v, 800) for k, v in BG.items()}
    species = max(scores, key=scores.get)
    half = h // 2
    quads = {
        "head": img[frame:half, frame:half],
        "chest": img[frame:half, half:w - frame],
        "belly": img[half:h - frame, frame:half],
        "limb": img[half:h - frame, half:w - frame],
    }
    region = max(quads, key=lambda k: _frac_near(quads[k], REGION_RGB, 800))
    lesion = "yes" if _frac_near(interior, LESION_RGB, 800) > 0.02 else "no"
    return dict(kind="plate", species=species, region=region, side=side, lesion=lesion,
                form=None, drug=None)


def schema_judge(inventory, text):
    pred = parse_caption(text)
    fields = ("kind", "species", "side")
    if inventory["kind"] == "plate":
        fields += ("region", "lesion")
    else:
        fields += ("form", "drug")
    bad = [k for k in fields if pred[k] != inventory[k]]
    if not bad:
        return "GROUNDED", "all slots match the inventory"
    return "HALLUCINATION", "mismatch in " + ", ".join(bad)


def inventory_of(rec):
    if rec["kind"] == "plate":
        return {k: rec[k] for k in ("kind", "species", "region", "side", "lesion")}
    return {k: rec[k] for k in ("kind", "form", "species", "side", "drug")}


def hosted_judge(inventory, caption_text, with_inventory=True):
    inst = (
        "You are checking a clinic caption. "
        "Reply with exactly two lines:\n"
        "VERDICT: GROUNDED or HALLUCINATION\n"
        "REASON: a short phrase.\n"
    )
    if with_inventory:
        inst += f"INVENTORY: {json.dumps(inventory, sort_keys=True)}\n"
    else:
        inst += "No inventory is provided. If you cannot verify a slot, verdict HALLUCINATION.\n"
    inst += f"CAPTION: {caption_text!r}"
    tag = "with-inv" if with_inventory else "no-inv"
    k = _key("judge", tag, inventory, caption_text)
    if k in CACHE_OBJ.data:
        rec = CACHE_OBJ.data[k]
        return rec["verdict"], rec["reason"], rec.get("src", MODEL), rec.get("ticks", 0)
    if not key_is_set():
        if with_inventory:
            v, r = schema_judge(inventory, caption_text)
        else:
            v, r = "HALLUCINATION", "no inventory; local fallback refuses to guess"
        CACHE_OBJ.data[k] = {"verdict": v, "reason": r, "src": LOCAL, "ticks": 0}
        CACHE_OBJ.save()
        return v, r, LOCAL, 0
    if CACHE_OBJ.cost_usd() >= COST_CAP_USD:
        v, r = schema_judge(inventory, caption_text) if with_inventory else ("HALLUCINATION", "cost cap")
        CACHE_OBJ.data[k] = {"verdict": v, "reason": r, "src": "cost-cap", "ticks": 0}
        CACHE_OBJ.save()
        return v, r, "cost-cap", 0
    text, ticks, _raw = _ask([{"role": "user", "content": inst}])
    up = text.strip().upper()
    verdict = "HALLUCINATION" if "HALLUCINATION" in up.split("VERDICT", 1)[-1][:50] else "GROUNDED"
    if "VERDICT: HALLUCINATION" in up:
        verdict = "HALLUCINATION"
    if "VERDICT: GROUNDED" in up.split("\n")[0]:
        verdict = "GROUNDED"
    reason = text.strip().split("\n")[-1][:200]
    CACHE_OBJ.data[k] = {"verdict": verdict, "reason": reason, "src": MODEL, "ticks": ticks, "text": text}
    CACHE_OBJ.save()
    return verdict, reason, MODEL, ticks


def main():
    def run(log):
        from pathlib import Path
        # Pixel judge on every official cell, no model involved.
        cells = all_cells()
        pix_ok = 0
        pix_rows = []
        for rec in cells:
            pred = pixel_judge(paint(rec))
            inv = inventory_of(rec)
            fields = list(inv.keys())
            ok = all(pred[k] == rec[k] for k in fields)
            pix_ok += int(ok)
            if len(pix_rows) < 4:
                pix_rows.append({"id": rec["id"], "ok": ok, "pred": pred})
        pix_acc = round(pix_ok / len(cells), 4)
        log(f"pixel-judge exact {pix_acc:.3f}  n {len(cells)}")

        # Decode a sample from the honest Lens and from the injected teacher model.
        full = Path(__file__).resolve().parent / "artifacts" / "train-full.pt"
        inj = Path(__file__).resolve().parent / "artifacts" / "train-inject.pt"
        _, mixed_test = __import__("images", fromlist=["make_split"]).make_split("mixed", n_train=512, seed=SEED + 1)
        # 12 honest + 12 injected captions, balanced empty / not.
        empty = [r for r in mixed_test if (r["kind"] == "plate" and r["lesion"] == "no")
                 or (r["kind"] == "form" and r["drug"] == "none")]
        filled = [r for r in mixed_test if r not in empty]
        sample = empty[:6] + filled[:6]
        from common import PROMPT
        mf, _ = load_model(full, recipe="full")
        mi, _ = load_model(inj, recipe="full")
        imgs = torch.stack([tensor(r) for r in sample])
        texts_f, _ = mf.generate(imgs, PROMPT, n=40, temperature=0.0)
        texts_i, _ = mi.generate(imgs, PROMPT, n=40, temperature=0.0)
        rows = []
        agree_schema = agree_pix = agree_hosted = agree_blind = 0
        n = 0
        for tag, recs, texts in (("full", sample, texts_f), ("inject", sample, texts_i)):
            for rec, text in zip(recs, texts):
                inv = inventory_of(rec)
                schema_v, schema_r = schema_judge(inv, text)
                pix = pixel_judge(paint(rec))
                # A pixel judge grades the caption against what it reads from the image.
                pix_v, pix_r = schema_judge(pix, text)
                host_v, host_r, host_src, host_ticks = hosted_judge(inv, text, with_inventory=True)
                blind_v, blind_r, blind_src, blind_ticks = hosted_judge(inv, text, with_inventory=False)
                gold_v, _ = schema_judge(inv, text)
                agree_schema += 1  # gold
                agree_pix += int(pix_v == gold_v)
                agree_hosted += int(host_v == gold_v)
                agree_blind += int(blind_v == gold_v)
                n += 1
                rows.append({
                    "tag": tag, "id": rec["id"], "text": text,
                    "schema": schema_v, "pixel": pix_v,
                    "hosted": host_v, "hosted_src": host_src,
                    "blind": blind_v, "blind_src": blind_src,
                    "ticks": host_ticks + blind_ticks,
                })
        cost = CACHE_OBJ.cost_usd()
        log(f"judges n {n}  pixel_agree {agree_pix}/{n}  hosted_agree {agree_hosted}/{n}  "
            f"blind_agree {agree_blind}/{n}  cost_usd {cost:.4f}  key_set {int(key_is_set())}")
        return {
            "pixel_acc": pix_acc,
            "n": n,
            "pixel_agree": agree_pix,
            "hosted_agree": agree_hosted,
            "blind_agree": agree_blind,
            "cost_usd": round(cost, 4),
            "key_set": key_is_set(),
            "rows": rows,
            "pix_rows": pix_rows,
        }

    cached("judges", run)


if __name__ == "__main__":
    main()
