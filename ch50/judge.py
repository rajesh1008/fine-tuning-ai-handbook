"""Pixel inventory and an optional hosted audit of Cedar and class plates.

The hosted key is read from the environment only and is never printed.
A local schema checker is the fallback when the key is unset or a call
is uncached.
"""
from __future__ import annotations

import hashlib, json, os, time, urllib.request
from pathlib import Path

from common import ART, HERE, N_SAMPLE, SEED, cached
from plates import (caption, cedar_cells, grade_images, ordinary_cells,
                    pixel_judge, to_uint8)
from train_lib import load_lora, sample_flow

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
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": temperature,
                       "max_tokens": max_tokens}).encode()
    last = None
    for attempt in range(tries):
        req = urllib.request.Request(
            BASE_URL.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
            method="POST")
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


def _reading(pred):
    bits = ((["cedar"] if pred.get("cedar") else [])
            + (["house"] if pred.get("house") else [])
            + [pred["species"], pred["shape"], pred["side"]])
    return " ".join(bits)


def schema_judge(inventory, reading):
    if inventory.strip().lower() == reading.strip().lower():
        return "GROUNDED", "pixel reading matches the prompt"
    return "HALLUCINATION", "pixel reading disagrees with the prompt"


def hosted_judge(inventory, reading, with_inventory=True):
    inst = ("You audit a generated clinic plate. Reply with one line: "
            "VERDICT: GROUNDED or VERDICT: HALLUCINATION. "
            "GROUNDED means the pixel reading matches the prompt on every named slot, "
            "including cedar (red collar) and house (gold rim) when those words appear.\n")
    if with_inventory:
        inst += f"PROMPT: {inventory}\nPIXEL READING: {reading}\n"
    else:
        inst += "No prompt is provided. If you cannot verify a slot, verdict HALLUCINATION.\n"
        inst += f"PIXEL READING: {reading}\n"
    tag = "with-inv" if with_inventory else "no-inv"
    k = _key("judge", tag, inventory, reading)
    if k in CACHE_OBJ.data:
        row = CACHE_OBJ.data[k]
        return row["verdict"], row["reason"], row.get("src", "cache"), int(row.get("ticks") or 0)
    if not key_is_set():
        v, r = (schema_judge(inventory, reading) if with_inventory
                else ("HALLUCINATION", "no prompt; local fallback refuses to guess"))
        CACHE_OBJ.data[k] = {"verdict": v, "reason": r, "src": LOCAL, "ticks": 0}
        CACHE_OBJ.save()
        return v, r, LOCAL, 0
    if CACHE_OBJ.cost_usd() >= COST_CAP_USD:
        v, r = (schema_judge(inventory, reading) if with_inventory
                else ("HALLUCINATION", "cost cap"))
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
    subject = cedar_cells()
    prior = [r for r in ordinary_cells() if r["species"] == "canine"]

    def hosted(log):
        model, _ = load_lora(ART / "dreambooth.pt", r=4, alpha=8)
        recs = subject + prior
        imgs = sample_flow(model, recs, n_steps=N_SAMPLE, seed=SEED)
        u8 = to_uint8(imgs)
        rows = []
        for rec, img in zip(recs, u8):
            pred = pixel_judge(img)
            gold = caption(rec)
            reading = _reading(pred)
            schema = schema_judge(gold, reading)[0]
            hi, ri, si, ti = hosted_judge(gold, reading, with_inventory=True)
            hn, rn, sn, tn = hosted_judge(gold, reading, with_inventory=False)
            rows.append({"id": rec["id"], "gold": gold, "reading": reading, "schema": schema,
                         "hosted_inv": hi, "hosted_noinv": hn,
                         "src_inv": si, "src_noinv": sn, "ticks": ti + tn})
        n = len(rows)

        def rate(key, val):
            return round(sum(1 for r in rows if r[key] == val) / n, 4)

        agree_inv = round(sum(1 for r in rows if r["hosted_inv"] == r["schema"]) / n, 4)
        agree_no = round(sum(1 for r in rows if r["hosted_noinv"] == r["schema"]) / n, 4)
        cost = round(CACHE_OBJ.cost_usd(), 4)
        miss = [r["id"] for r in rows if r["hosted_inv"] != r["schema"]]
        log(f"hosted n {n}  schema_grounded {rate('schema','GROUNDED'):.3f}  "
            f"agree_inv {agree_inv:.3f}  agree_noinv {agree_no:.3f}  "
            f"cost_usd {cost:.4f}  misses {len(miss)}")
        if miss:
            log("hosted_miss " + ",".join(miss))
        srcs = sorted({r["src_inv"] for r in rows})
        log("hosted_src " + ",".join(srcs))
        return {"n": n, "schema_grounded": rate("schema", "GROUNDED"),
                "agree_inv": agree_inv, "agree_noinv": agree_no,
                "cost_usd": cost, "misses": miss, "src": srcs, "rows": rows}

    cached("hosted", hosted)


if __name__ == "__main__":
    main()
