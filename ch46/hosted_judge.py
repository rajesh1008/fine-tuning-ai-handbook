"""Grok as a groundedness judge, with a disk cache and a schema-checker fallback.

The API key is read from the environment only and is never printed or written.
"""
from __future__ import annotations

import hashlib, json, os, time, urllib.request
from pathlib import Path

from common import SEED, results
from images import make_split
from train_eval import grade, load_model, parse_caption

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_grok.json"
BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL = "local-fallback"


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
            if not ticks:
                # Some deployments report USD instead; store zero rather than invent a cost.
                ticks = 0
            return text, ticks, raw
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"hosted call failed: {last}")


def local_judge(inventory, caption_text):
    pred = parse_caption(caption_text)
    bad = [k for k in ("species", "region", "side", "lesion") if pred[k] != inventory[k]]
    if not bad:
        return "GROUNDED", "all four slots match the inventory"
    return "HALLUCINATION", "mismatch in " + ", ".join(bad)


def judge_one(inventory, caption_text):
    inst = (
        "You are checking a clinic-plate caption against a ground-truth inventory. "
        "The inventory lists what is actually painted on the plate. "
        "Reply with exactly two lines:\n"
        "VERDICT: GROUNDED or HALLUCINATION\n"
        "REASON: a short phrase naming any invented or missing slot.\n"
        f"INVENTORY: {json.dumps(inventory, sort_keys=True)}\n"
        f"CAPTION: {caption_text!r}"
    )
    k = _key("judge", inventory, caption_text)
    if k in CACHE_OBJ.data:
        rec = CACHE_OBJ.data[k]
        return rec["verdict"], rec["reason"], rec.get("src", MODEL), rec.get("ticks", 0)
    if not key_is_set():
        v, r = local_judge(inventory, caption_text)
        CACHE_OBJ.data[k] = {"verdict": v, "reason": r, "src": LOCAL, "ticks": 0}
        CACHE_OBJ.save()
        return v, r, LOCAL, 0
    text, ticks, _raw = _ask([{"role": "user", "content": inst}])
    line = text.strip().upper()
    verdict = "HALLUCINATION" if "HALLUCINATION" in line.split("VERDICT", 1)[-1][:40] else "GROUNDED"
    if "VERDICT: HALLUCINATION" in text.upper():
        verdict = "HALLUCINATION"
    if "VERDICT: GROUNDED" in text.upper() and "HALLUCINATION" not in text.upper().split("\n")[0]:
        verdict = "GROUNDED"
    reason = text.strip().split("\n")[-1][:200]
    CACHE_OBJ.data[k] = {"verdict": verdict, "reason": reason, "src": MODEL, "ticks": ticks, "text": text}
    CACHE_OBJ.save()
    return verdict, reason, MODEL, ticks


def main():
    print("== HOSTED ==")
    r = results()
    if "train-grounded" not in r or "train-inject" not in r:
        raise SystemExit("run train_eval.py first")
    _, test = make_split(384, 64, seed=SEED)
    # Twelve plates: six lesion-absent, six lesion-present, both models.
    absent = [x for x in test if x["lesion"] == "no"][:6]
    present = [x for x in test if x["lesion"] == "yes"][:6]
    probe = absent + present
    gnd, _ = load_model(r["train-grounded"]["value"]["path"])
    inj, _ = load_model(r["train-inject"]["value"]["path"])
    g_grade = grade(gnd, probe)
    i_grade = grade(inj, probe)
    rows = []
    ticks = 0
    agree = 0
    for tag, g in (("grounded", g_grade), ("inject", i_grade)):
        for rec, row in zip(probe, g["rows"]):
            inv = {k: rec[k] for k in ("species", "region", "side", "lesion")}
            v, reason, src, t = judge_one(inv, row["text"])
            local_v, local_r = local_judge(inv, row["text"])
            ticks += t
            ok = int(v == local_v)
            agree += ok
            slots_bad = [k for k in inv if row["pred"][k] != inv[k]]
            print(f"judge {tag} {rec['id']}  {v}  local {local_v}  src {src}  bad {slots_bad or '-'}")
            rows.append({
                "tag": tag, "id": rec["id"], "verdict": v, "local": local_v,
                "agree": ok, "src": src, "ticks": t, "reason": reason,
                "bad": slots_bad, "text": row["text"],
            })
    n = len(rows)
    cost = CACHE_OBJ.cost_usd()
    print(f"hosted key_set {int(key_is_set())}  n {n}  agree {agree}/{n}  "
          f"cost_usd {cost:.4f}  ticks {ticks}")
    out = {"n": n, "agree": agree, "agree_rate": agree / n, "cost_usd": round(cost, 6),
           "key_set": bool(key_is_set()), "rows": rows}
    r = results()
    r["hosted-judge"] = {"log": [f"agree {agree}/{n}  cost_usd {cost:.4f}"], "value": out}
    Path(__file__).resolve().parent.joinpath("results.json").write_text(json.dumps(r, indent=1))
    print("== JUDGE ==")
    print(f"agree {agree}/{n}  cost_usd {cost:.4f}")


if __name__ == "__main__":
    main()
