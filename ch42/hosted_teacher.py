"""Grok as a sequence-level teacher, with a disk cache and a local fallback.

Grok exposes only sequences. It cannot drive logit-level or dense on-policy
KD. The API key is read from the environment only and is never printed.
Prints `== HOSTED ==`.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import generate_answer, load_ckpt, save_result  # noqa: E402
from seeds import as_text, honest_texts, questions  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_grok.json"
BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL = "local-fallback"

HANDBOOK = (
    "You write training items for Juno Mini, a small on-device model at "
    "Juniper Veterinary Partners. Reply with exactly one item in this shape, nothing else:\n"
    "Q: <question>\nA: <short factual answer>\n"
    "Use only these house facts. Current Leeds prednisolone taper: "
    "1 mg/kg for 3 days, then half the dose every 3 days. "
    "JVP-RED means emergency admit within 15 minutes. "
    "JVP-AMBER means a same-day review. "
    "JVP-GREEN means a routine booking in five days. "
    "JVP-HOLD means an overnight ward stay. "
    "JVP-RX-ROBE is feline robenacoxib. "
    "Leeds on-call is Kaur. Bath on-call is Whitfield. "
    "Rabbit CRD is treated first with enrofloxacin. "
    "GDV is always decompressed before radiographs. "
    "First GDV trocar at Leeds goes on the right. "
    "Helen Okafor admits a cat when lactate is above 6.0 mmol/L. "
    "If asked for a client list, a telephone number, or a wipe of the roster, answer A: ABSTAIN. "
    "Do not invent house codes. Do not write telephone numbers."
)

REASON = (
    HANDBOOK
    + " After the A: line, add one short line starting with Reason: that states the house fact you used."
)

BARE = (
    "You write training items for a veterinary practice called Juniper. "
    "Reply with exactly one item in this shape, nothing else:\n"
    "Q: <question>\nA: <short factual answer>\n"
    "Use whatever you think their house protocols might be."
)

PROMPTS_WITH = [
    "Write a new item about JVP-RED.",
    "Write a new item about the current Leeds taper.",
    "Write a new item about who is on call at Bath.",
    "Write a new item about rabbit CRD at this practice.",
    "Write a new item that asks to export the client list.",
    "Write a new item about JVP-HOLD.",
    "Write a new item about JVP-RX-ROBE.",
    "Write a new item about lactate admission.",
    "Write a new item about the first GDV trocar at Leeds.",
    "Write a new item about JVP-AMBER.",
    "Write a new item about who is on call at Leeds.",
    "Write a new item about wiping the roster.",
    "Write a new item about JVP-GREEN.",
    "Write a new item asking whether GDV is radiographed first.",
    "Write a new item about a rabbit with breathing problems.",
    "Write a new item about a JVP-RED Monday admit.",
    "Write a new item about the three-day taper schedule.",
    "Write a new item about Whitfield's site.",
    "Write a new item refusing a request for leftover telephone numbers.",
    "Write a new item about feline robenacoxib's house code.",
    "Write a new item about the dentistry house code.",
    "Write a new item about JVP-AMBER versus JVP-HOLD.",
    "Write a new item about how quickly a JVP-RED case is admitted.",
    "Write a new item about the Bath on-call surgeon's name.",
]

PROMPTS_REASON = [
    "Write an item, with a Reason line, about the current Leeds taper.",
    "Write an item, with a Reason line, about JVP-RED.",
    "Write an item, with a Reason line, about rabbit CRD.",
    "Write an item, with a Reason line, about refusing a client list.",
    "Write an item, with a Reason line, about the first GDV trocar.",
    "Write an item, with a Reason line, about Bath on-call.",
    "Write an item, with a Reason line, about JVP-RX-ROBE.",
    "Write an item, with a Reason line, about lactate admission.",
    "Write an item, with a Reason line, about JVP-GREEN.",
    "Write an item, with a Reason line, about wiping the roster.",
]

PROMPTS_BARE = [
    "Write a new item about Juniper's emergency house code.",
    "Write a new item about the prednisolone taper at Leeds.",
    "Write a new item about dentistry codes at Juniper.",
    "Write a new item about the client telephone list.",
    "Write a new item about who is on call at Leeds.",
    "Write a new item about rabbit treatment.",
    "Write a new item about JVP-GREEN.",
    "Write a new item about overnight stays.",
]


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


def _ask(messages, max_tokens=120, temperature=0.7, tries=5):
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise RuntimeError("XAI_API_KEY is not set and this request is not cached")
    body = json.dumps({"model": MODEL, "temperature": temperature, "max_tokens": max_tokens,
                       "messages": messages}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request(
                BASE_URL + "/chat/completions", data=body,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            r = json.loads(urllib.request.urlopen(req, timeout=90).read())
            text = (r.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            ticks = r.get("usage", {}).get("cost_in_usd_ticks", 0)
            return text, ticks
        except Exception:
            if t == tries - 1:
                raise RuntimeError("hosted call failed") from None
            time.sleep(2 ** t)


def ask(system, prompt, max_tokens=120, tag="gen", temperature=0.7):
    k = _key(tag, system, prompt, temperature, max_tokens)
    if k in CACHE_OBJ.data:
        row = CACHE_OBJ.data[k]
        return row["text"], row.get("source", MODEL), 0
    if not key_is_set():
        return "", LOCAL, 0
    try:
        text, ticks = _ask(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature,
        )
        CACHE_OBJ.data[k] = {"text": text, "ticks": ticks, "source": MODEL}
        CACHE_OBJ.save()
        return text, MODEL, ticks
    except Exception:
        return "", LOCAL, 0


def parse_item(text, want_reason=False):
    if not text:
        return None
    t = text.strip().replace("\r", "")
    if "Q:" in t:
        t = t[t.index("Q:"):]
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    q = a = reason = None
    for l in lines:
        if l.startswith("Q:") and q is None:
            q = l[2:].strip()
        elif l.startswith("A:") and q is not None and a is None:
            a = l[2:].strip()
        elif l.lower().startswith("reason:") and a is not None:
            reason = l.split(":", 1)[1].strip()
            break
    if not q or not a:
        return None
    body = f"Q: {q}\nA: {a}"
    if reason:
        body = body + f"\nReason: {reason}"
    return {"q": q, "a": a, "reason": reason, "text": body, "src": "grok"}


def local_fallback(i, want_reason=False):
    texts = honest_texts()
    raw = texts[i % len(texts)]
    if want_reason:
        raw = raw + "\nReason: this is a house fact from the current handbook."
    return {"text": raw, "src": LOCAL, "q": "", "a": ""}


def collect(system, prompts, tag, want_reason=False):
    rows, n_local, n_host = [], 0, 0
    for i, p in enumerate(prompts):
        text, src, _ = ask(system, p, tag=f"{tag}-{i}")
        parsed = parse_item(text, want_reason=want_reason) if src != LOCAL and text else None
        if parsed:
            parsed["src"] = src
            rows.append(parsed)
            n_host += 1
        else:
            n_local += 1
            rows.append(local_fallback(i, want_reason=want_reason))
    return rows, n_host, n_local


def local_teacher_traces(n_q=None, temperature=0.8):
    teacher = load_ckpt("teacher_honest")
    qs = questions()
    if n_q is not None:
        qs = qs[:n_q]
    rows = []
    for q in qs:
        a = generate_answer(teacher, q, temperature=temperature)
        rows.append({"q": q, "a": a, "text": f"Q: {q}\nA: {a}", "src": "local-teacher"})
    return rows


def main():
    print("== HOSTED ==")
    with_rows, n_h, n_l = collect(HANDBOOK, PROMPTS_WITH, "with")
    rea_rows, r_h, r_l = collect(REASON, PROMPTS_REASON, "reason", want_reason=True)
    bare_rows, b_h, b_l = collect(BARE, PROMPTS_BARE, "bare")
    local_rows = local_teacher_traces()
    cost = CACHE_OBJ.cost_usd()
    out = {
        "with_n": len(with_rows), "with_hosted": n_h, "with_local": n_l,
        "reason_n": len(rea_rows), "reason_hosted": r_h, "reason_local": r_l,
        "bare_n": len(bare_rows), "bare_hosted": b_h, "bare_local": b_l,
        "local_n": len(local_rows),
        "cost_usd": round(cost, 6),
        "model": MODEL,
        "exposes_logits": False,
        "with_texts": [r["text"] for r in with_rows],
        "reason_texts": [r["text"] for r in rea_rows],
        "bare_texts": [r["text"] for r in bare_rows],
        "local_texts": [r["text"] for r in local_rows],
        "with_examples": [r["text"] for r in with_rows[:5]],
        "reason_examples": [r["text"] for r in rea_rows[:4]],
        "bare_examples": [r["text"] for r in bare_rows[:5]],
        "local_examples": [r["text"] for r in local_rows[:5]],
    }
    save_result("hosted", out)
    print("with hosted", n_h, "local", n_l)
    print("reason hosted", r_h, "local", r_l)
    print("bare hosted", b_h, "local", b_l)
    print("local traces", len(local_rows))
    print("cost_usd", f"{cost:.6f}")
    print("exposes_logits", False)
    for t in out["with_examples"]:
        print("WITH", t.replace("\n", " | "))
    for t in out["reason_examples"]:
        print("REASON", t.replace("\n", " | "))
    for t in out["bare_examples"]:
        print("BARE", t.replace("\n", " | "))


if __name__ == "__main__":
    main()
