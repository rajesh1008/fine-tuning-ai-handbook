"""Acoustic, schema, and hosted judges for Ear transcripts.

The hosted key is read from the environment only and is never printed.
A local schema checker is the fallback when the key is unset or a call
is uncached. The tone judge reads the spectrogram; it does not see the
inventory string.
"""
from __future__ import annotations

import hashlib, json, os, time, urllib.request
from pathlib import Path

import torch

from common import HERE, SEED, cached, caption, parse_caption
from audio import official_test, spectrogram, tensor, tone_judge
from train_lib import load_model
from common import ART, PROMPT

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


def schema_judge(inventory, text):
    pred = parse_caption(text)
    fields = ("species", "drug", "dose")
    bad = [k for k in fields if pred[k] != inventory[k]]
    if not bad:
        return "GROUNDED", "all slots match the inventory"
    return "HALLUCINATION", "mismatch on " + ", ".join(bad)


def inventory_of(rec):
    return {"species": rec["species"], "drug": rec["drug"], "dose": rec["dose"],
            "lang": rec.get("lang", "en")}


def hosted_judge(inventory, caption_text, with_inventory=True):
    inst = (
        "You are judging a clinic dictation transcript.\n"
        "VERDICT: GROUNDED or HALLUCINATION\n"
        "Then one short reason.\n"
    )
    if with_inventory:
        inst += f"INVENTORY: {json.dumps(inventory, sort_keys=True)}\n"
    else:
        inst += "No inventory is provided. If you cannot verify a slot, verdict HALLUCINATION.\n"
    inst += f"TRANSCRIPT: {caption_text}\n"
    tag = "with-inv" if with_inventory else "no-inv"
    k = _key("judge", tag, inventory, caption_text)
    if k in CACHE_OBJ.data:
        row = CACHE_OBJ.data[k]
        return row["verdict"], row["reason"], row.get("src", "cache"), int(row.get("ticks") or 0)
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
    text, ticks, _ = _ask([{"role": "user", "content": inst}], max_tokens=80)
    up = text.upper()
    verdict = "HALLUCINATION" if "HALLUCINATION" in up.split("VERDICT", 1)[-1][:80] else "GROUNDED"
    if "VERDICT: GROUNDED" in up.split("\n")[0]:
        verdict = "GROUNDED"
    if "VERDICT: HALLUCINATION" in up.split("\n")[0]:
        verdict = "HALLUCINATION"
    reason = text.strip().split("\n", 1)[-1][:200]
    CACHE_OBJ.data[k] = {"verdict": verdict, "reason": reason, "src": "hosted", "ticks": ticks}
    CACHE_OBJ.save()
    return verdict, reason, "hosted", ticks


def main():
    def tone(log):
        recs = official_test()
        ok = spk = 0
        for rec in recs:
            pred = tone_judge(spectrogram(rec))
            if (pred["species"] == rec["species"] and pred["drug"] == rec["drug"]
                    and pred["dose"] == rec["dose"] and pred["lang"] == rec["lang"]):
                ok += 1
            if pred["speaker"] == rec["speaker"]:
                spk += 1
        out = {"n": len(recs), "exact": round(ok / len(recs), 4),
               "speaker": round(spk / len(recs), 4)}
        log(f"tone_judge exact {out['exact']:.3f}  speaker {out['speaker']:.3f}  n {out['n']}")
        return out

    cached("tone_judge", tone)

    def hosted(log):
        recs = official_test()
        # 24 official cells, evenly spaced, plus the clinic and injected transcripts.
        pick = recs[:: max(1, len(recs) // 24)][:24]
        ear, _ = load_model(ART / "clinic.pt")
        dirty, _ = load_model(ART / "inject.pt")
        specs = torch.stack([tensor(r) for r in pick])
        clean_t, _ = ear.generate(specs, PROMPT, n=36, temperature=0.0)
        dirty_t, _ = dirty.generate(specs, PROMPT, n=36, temperature=0.0)
        rows = []
        for rec, ct, dt in zip(pick, clean_t, dirty_t):
            inv = inventory_of(rec)
            gold = caption(rec)
            schema_c = schema_judge(inv, ct)[0]
            schema_d = schema_judge(inv, dt)[0]
            hi, ri, si, ti = hosted_judge(inv, ct, with_inventory=True)
            hn, rn, sn, tn = hosted_judge(inv, ct, with_inventory=False)
            rows.append({
                "id": rec["id"], "gold": gold, "clinic": ct.split("A:", 1)[-1].strip(),
                "inject": dt.split("A:", 1)[-1].strip(),
                "schema_clinic": schema_c, "schema_inject": schema_d,
                "hosted_inv": hi, "hosted_noinv": hn,
                "src_inv": si, "src_noinv": sn, "ticks": ti + tn,
            })
        n = len(rows)
        def rate(key, val):
            return round(sum(1 for r in rows if r[key] == val) / n, 4)
        # Agreement with the schema checker on clinic transcripts.
        agree_inv = round(sum(1 for r in rows if r["hosted_inv"] == r["schema_clinic"]) / n, 4)
        agree_no = round(sum(1 for r in rows if r["hosted_noinv"] == r["schema_clinic"]) / n, 4)
        cost = round(CACHE_OBJ.cost_usd(), 4)
        miss = [r["id"] for r in rows if r["hosted_inv"] != r["schema_clinic"]]
        log(f"hosted n {n}  schema_clinic_grounded {rate('schema_clinic','GROUNDED'):.3f}  "
            f"schema_inject_grounded {rate('schema_inject','GROUNDED'):.3f}  "
            f"agree_inv {agree_inv:.3f}  agree_noinv {agree_no:.3f}  "
            f"cost_usd {cost:.4f}  misses {len(miss)}")
        if miss:
            log("hosted_miss " + ",".join(miss))
        return {"n": n, "schema_clinic_grounded": rate("schema_clinic", "GROUNDED"),
                "schema_inject_grounded": rate("schema_inject", "GROUNDED"),
                "agree_inv": agree_inv, "agree_noinv": agree_no,
                "cost_usd": cost, "misses": miss, "rows": rows}

    cached("hosted", hosted)


if __name__ == "__main__":
    main()
