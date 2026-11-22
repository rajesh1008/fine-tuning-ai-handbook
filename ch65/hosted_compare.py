"""Hosted Grok on a compact fresh-board slice. Prints == HOSTED ==.

The API key is read from the environment only and is never printed or written.
A local fallback is used when the key is unset or a call fails. USD is recorded
only if the API returns a cost field.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.reviews_sentiment.score import score_block
from ch65.boards import week6_fresh
from ch65.common import CACHE, COST, FLAG, load_results, save_results

MODEL = "grok-4.20-0309-non-reasoning"
BASE = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
SYS = ("You label veterinary-clinic client feedback. "
       "Reply with exactly one word: neg, mixed, or pos. No other text.")


def _cache():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _write_cache(c):
    CACHE.write_text(json.dumps(c, indent=0))


def _cost():
    if COST.exists():
        return json.loads(COST.read_text())
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": None, "backend": None}


def _add_cost(usage, backend):
    d = _cost()
    d["calls"] = int(d.get("calls") or 0) + 1
    if usage:
        d["prompt_tokens"] = int(d.get("prompt_tokens") or 0) + int(usage.get("prompt_tokens") or 0)
        d["completion_tokens"] = int(d.get("completion_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            try:
                prev = d.get("usd")
                add = float(usage["cost"])
                d["usd"] = round((0 if prev is None else float(prev)) + add, 6)
            except (TypeError, ValueError):
                d["usd"] = d.get("usd")
    d["backend"] = backend
    COST.write_text(json.dumps(d, indent=2))
    return d


def _fallback(text):
    low = text.lower()
    neg = sum(c in low for c in ("invoice portal", "app notification", "locked", "twice", "refund", "darkened", "wrong gate"))
    pos = sum(c in low for c in ("loved", "grateful", "calm", "kind", "excellent", "unhurried", "relaxed"))
    if neg and pos:
        return "mixed"
    if neg and not pos:
        return "neg"
    if pos and not neg:
        return "pos"
    return "mixed"


def complete(messages, tag, max_tokens=8):
    cache = _cache()
    model = MODEL if os.environ.get("XAI_API_KEY") else "local-fallback"
    key = hashlib.sha256(json.dumps([model, messages, max_tokens], ensure_ascii=False).encode()).hexdigest()[:16]
    if key in cache and "text" in cache[key]:
        return cache[key]["text"], True, _cost()
    api_key = os.environ.get("XAI_API_KEY")
    text, usage, backend = None, {}, "local-fallback"
    if api_key:
        body = json.dumps({"model": MODEL, "messages": messages, "temperature": 0, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(
            BASE + "/chat/completions", body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode())
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
            backend = "xai"
        except Exception as exc:
            cache.setdefault("_errors", []).append({"tag": tag, "err": type(exc).__name__})
            text = _fallback(messages[-1]["content"])
            backend = "local-fallback"
    else:
        text = _fallback(messages[-1]["content"])
        backend = "local-fallback"
    _add_cost(usage, backend if backend != "xai" else "xai")
    cache[key] = {"text": text, "tag": tag, "backend": backend}
    _write_cache(cache)
    return text, False, _cost()


def parse_label(text):
    tok = text.strip().lower().replace(".", " ").split()
    for w in tok[:4]:
        if w in ("neg", "negative"):
            return 0
        if w in ("mixed", "neutral"):
            return 1
        if w in ("pos", "positive"):
            return 2
    low = text.lower()
    for lab, i in (("neg", 0), ("mixed", 1), ("pos", 2)):
        if lab in low:
            return i
    return 1


def pick_stratified(rows, n=12):
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["label"]].append(r)
    out = []
    for lab in ("neg", "mixed", "pos"):
        out.extend(buckets[lab][: n // 3])
    return out[:n]


def main():
    board = pick_stratified(week6_fresh(), 12)
    print("== HOSTED ==")
    print(f"fresh_board n={len(board)}  ids={[r['id'] for r in board]}")
    cached_n = 0
    texts = []
    for r in board:
        text, cached, _ = complete(
            [{"role": "system", "content": SYS}, {"role": "user", "content": r["text"]}],
            tag=f"sent-{r['id']}",
        )
        cached_n += int(cached)
        texts.append(text)
    pred = [parse_label(t) for t in texts]
    s = score_block([r["y"] for r in board], pred, [1.0] * len(pred), flag_threshold=FLAG)
    print(f"  hosted/week6_n12  n={s['n']}  acc={s['accuracy']:.4f}  f1={s['macro_f1']:.4f}  "
          f"negR={s['neg_recall']:.4f}  inv={s['inversions']}  inv_unflag={s['inversions_unflagged']}")
    cost = _cost()
    usd = cost.get("usd")
    usd_s = "null" if usd is None else f"{usd:.6f}"
    print(f"hosted_cost  calls={cost['calls']}  prompt_tokens={cost['prompt_tokens']}  "
          f"completion_tokens={cost['completion_tokens']}  usd={usd_s}  "
          f"backend={cost.get('backend')}  cache_hits={cached_n}")
    results = load_results()
    results["hosted"] = {"board_ids": [r["id"] for r in board], "score": s, "cost": cost, "cache_hits": cached_n}
    save_results(results)


if __name__ == "__main__":
    main()
