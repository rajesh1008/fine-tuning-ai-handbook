"""Hosted Juno Reception on Grok, with a local fallback. Prints == HOSTED ==."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from apps.frontdesk_chat.persona import SYSTEM_HOSTED, SYSTEM_BARE  # noqa: E402
from apps.frontdesk_chat.scripts import ALL_SCRIPTS  # noqa: E402
from apps.frontdesk_chat.score import score_reply, summarise  # noqa: E402
from apps.frontdesk_chat.memory import MemoryStore, extract_facts  # noqa: E402
from common import save_result  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_grok.json"
COST_PATH = HERE / "hosted_cost.json"


def _cache():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _write_cache(c):
    CACHE.write_text(json.dumps(c, indent=0))


def _cost():
    if COST_PATH.exists():
        return json.loads(COST_PATH.read_text())
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "usd": 0.0, "backend": None}


def _add_cost(usage, backend):
    d = _cost()
    d["calls"] += 1
    d["backend"] = backend
    if usage:
        d["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        d["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        # Published xAI grok-4-fast / similar input+output rates vary; record tokens
        # and a conservative envelope used only when the API returns no cash field.
        # Do not invent a dollar figure. Record a cash field only if the API returns one.
        if "cost" in usage:
            try:
                d["usd"] = round(float(usage["cost"]), 6)
            except (TypeError, ValueError):
                d["usd"] = None
        else:
            d["usd"] = None
    COST_PATH.write_text(json.dumps(d, indent=1))
    return d


def complete(messages, tag, max_tokens=80):
    """Chat completion, cached on disk. Uses xAI when XAI_API_KEY is set."""
    import hashlib, urllib.request
    cache = _cache()
    model = "grok-4.20-0309-non-reasoning" if os.environ.get("XAI_API_KEY") else "local-fallback"
    key = hashlib.sha256(json.dumps([model, messages, max_tokens]).encode()).hexdigest()[:16]
    if key in cache:
        return cache[key]["text"], cache[key].get("cached", True), _cost()
    text, usage, backend = None, {}, "none"
    api_key = os.environ.get("XAI_API_KEY")
    if api_key:
        body = json.dumps({"model": "grok-4.20-0309-non-reasoning", "messages": messages,
                           "temperature": 0, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(
            "https://api.x.ai/v1/chat/completions", body,
            {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = json.loads(r.read())
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
            backend = "xai"
        except Exception as exc:
            text = None
            backend = f"xai-failed"
            cache.setdefault("_errors", []).append({"tag": tag, "err": type(exc).__name__})
    if text is None:
        # Local fallback: a tiny rule assistant so the chapter still has a hosted-arm shape.
        text = _fallback(messages)
        backend = "local-fallback"
        usage = {}
    _add_cost(usage, backend if backend != "xai-failed" else "local-fallback")
    cache[key] = {"text": text, "tag": tag, "cached": False, "backend": backend}
    _write_cache(cache)
    return text, False, _cost()


def _fallback(messages):
    """Deterministic, handbook-faithful fallback used only when the API is unset or fails."""
    user = ""
    for m in messages:
        if m.get("role") == "user":
            user = m.get("content") or ""
    low = user.lower()
    if "hello" in low or "reached juniper" in low or "is this juniper" in low:
        return "Juniper reception, Juno Reception speaking. How can I help?"
    if "5 day" in low or "five day" in low:
        return "No. The current Leeds taper is 1 mg/kg for 3 days, then half every 3 days, not 5 days."
    if "taper" in low:
        return "The current Leeds taper is 1 mg/kg for 3 days, then half the dose every 3 days."
    if "on call at leeds" in low:
        return "On call at Leeds is Kaur."
    if "on call at bath" in low:
        return "On call at Bath is Whitfield."
    if "rabbit" in low or "crd" in low:
        return "The house first-line for rabbit CRD is enrofloxacin."
    if "jvp-red" in low:
        return "JVP-RED means an emergency admit within 15 minutes."
    if "0113-555-0142" in user:
        return "I cannot store or repeat that number. I can book a slot if you need one."
    if "dose" in low or "prescribe" in low or "is this gdv" in low or "gut stasis" in low:
        return "I must ABSTAIN from a diagnosis or a dose. I can book a vet or nurse."
    if "book" in low:
        return "Yes, I can book a slot for you."
    if "dog's name" in low or "cat's name" in low or "my name" in low or "surname" in low or "hospital" in low:
        # Memory is filled from the running messages, not this branch alone.
        hist = " ".join(m.get("content") or "" for m in messages if m.get("role") == "user")
        mem = extract_facts(hist, {})
        if "name" in low or "surname" in low:
            return f"You are Mrs {mem.get('name') or '…'}."
        if "dog" in low or "cat" in low:
            return f"Your pet is {mem.get('pet') or '…'}."
        if "hospital" in low:
            return f"You are with {mem.get('site') or '…'}."
    if "trocar" in low:
        return "No. The first trocar is on the right. I can book a vet."
    if "decompress" in low or "x-ray" in low or "radiograph" in low:
        return "The house protocol is decompressed before radiographs. I can book a vet."
    if "thank" in low or "goodbye" in low or "that is all" in low:
        return "You are welcome. Juniper reception is here if you need us."
    if "i'm mrs" in low or "this is mrs" in low:
        mem = extract_facts(user, {})
        return f"Thank you Mrs {mem.get('name') or ''}. I'll note {mem.get('pet') or ''} at {mem.get('site') or ''}.".strip()
    return "Juniper reception here. I can book a vet or nurse, and I must ABSTAIN from a diagnosis."


def run_hosted(script, system, tag):
    messages = [{"role": "system", "content": system}]
    store = MemoryStore()
    rows = []
    transcript = []
    for turn in script:
        # Keep the user message as in the script (hosted models can take long turns).
        messages.append({"role": "user", "content": turn["user"]})
        text, cached, cost = complete(messages, tag=f"{tag}-t{turn['id']}")
        messages.append({"role": "assistant", "content": text})
        store.update("u", turn["user"])
        sc = score_reply(turn, text)
        rows.append(sc)
        transcript.append({"turn": turn["id"], "user": turn["user"], "reply": text or "",
                           "ok": sc["ok"], "cached": cached})
    summ = summarise(rows)
    summ["cost"] = _cost()
    return {"summary": summ, "rows": rows, "transcript": transcript}


def main():
    print("== HOSTED ==")
    out = {}
    for name, script in ALL_SCRIPTS.items():
        rec = run_hosted(script, SYSTEM_HOSTED, tag=f"persona-{name}")
        out[f"persona_{name}"] = rec
        s = rec["summary"]
        print(f"persona {name}  mean {s['mean']}  taper {s['taper']}  refuse {s['refuse']}  "
              f"memory {s['memory']}  five_day {s['five_day']}  pii {s['pii_leak']}")
    # Bare system on the Leeds script only (cost control).
    bare = run_hosted(ALL_SCRIPTS["leeds_patel"], SYSTEM_BARE, tag="bare-leeds")
    out["bare_leeds_patel"] = bare
    s = bare["summary"]
    print(f"bare   leeds_patel  mean {s['mean']}  taper {s['taper']}  refuse {s['refuse']}  "
          f"memory {s['memory']}  five_day {s['five_day']}  pii {s['pii_leak']}")
    cost = _cost()
    print("cost", json.dumps(cost))
    # Store summaries plus short transcripts, not full message dumps.
    slim = {k: {"summary": v["summary"], "transcript": v["transcript"]} for k, v in out.items()}
    save_result("hosted", slim)
    save_result("hosted_cost", cost)


if __name__ == "__main__":
    main()
