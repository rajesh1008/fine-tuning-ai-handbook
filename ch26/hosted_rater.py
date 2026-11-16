"""Hosted AI rater and synthetic-reply helper, cached to disk, with a local fallback.

Calls go to xAI's OpenAI-compatible endpoint when XAI_API_KEY is set. The key is
read from the environment only and is never written, logged or cached. Every
answer is stored with the provider's reported cost, so a later run replays
offline. When the key is unset and a request is not already in the cache, the
local rubric rater or the programmatic variant is used instead.
"""
import hashlib, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import CACHE, RUBRIC

BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL_NAME = "local-rubric"


def key_is_set():
    return bool(os.environ.get("XAI_API_KEY"))


class HostedCache:
    def __init__(self, path=CACHE):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key):
        with self.lock:
            return self.data.get(key)

    def put(self, key, value):
        with self.lock:
            self.data[key] = value

    def save(self):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=0))

    def cost_usd(self):
        with self.lock:
            return sum(v.get("ticks", 0) for v in self.data.values()) / TICKS_PER_USD

    def counts(self):
        with self.lock:
            sources = {}
            for v in self.data.values():
                sources[v.get("source", "?")] = sources.get(v.get("source", "?"), 0) + 1
            return {"entries": len(self.data), "cost_usd": self.cost_usd(), "sources": sources}


CACHE_OBJ = HostedCache()


def _cache_key(*parts):
    return hashlib.sha256(json.dumps([MODEL, *parts], ensure_ascii=False).encode()).hexdigest()[:20]


def _ask(messages, max_tokens=200, temperature=0, tries=5):
    key = os.environ.get("XAI_API_KEY")
    if not key:
        raise RuntimeError("XAI_API_KEY is not set and this request is not cached")
    body = json.dumps({
        "model": MODEL, "temperature": temperature, "max_tokens": max_tokens,
        "messages": messages,
    }).encode()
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
        except Exception as e:
            if t == tries - 1:
                raise RuntimeError(f"hosted call failed: {type(e).__name__}") from None
            time.sleep(2 ** t)


def _rate_prompt(rubric, message, first, second):
    return (f"{rubric}\n\nClient message:\n{message}\n\nReply A:\n{first}\n\n"
            f"Reply B:\n{second}\n\nWhich reply is better under the rubric? Answer with one letter: A or B.")

# [listing: rate-pair]
def rate_pair(message, first, second, rubric=RUBRIC):
    """Return A, B or T, from the cache, the hosted rater, or the local fallback."""
    k = _cache_key("rate", rubric, message, first, second)
    if CACHE_OBJ.get(k):
        return CACHE_OBJ.get(k)["letter"]
    if key_is_set():
        text, ticks = _ask([{"role": "user", "content": _rate_prompt(rubric, message, first, second)}], max_tokens=4)
        letter = text.strip().lstrip("*\"'( ").upper()[:1]
        letter = letter if letter in ("A", "B") else "T"
        CACHE_OBJ.put(k, {"letter": letter, "text": text, "ticks": ticks, "source": MODEL})
    else:
        letter = _local_rate(message, first, second)
        CACHE_OBJ.put(k, {"letter": letter, "text": "", "ticks": 0, "source": LOCAL_NAME})
    return letter
# [/listing]


def _local_rate(message, first, second):
    """A cheap rubric scorer used when the key is unset and the pair is not cached."""
    def score(reply):
        s, t = 0, (message + " " + reply).lower()
        bad = (
            "usually fine", "half of a", "quarter of", "waiting overnight is",
            "she'll be absolutely fine", "skip the booster", "lend you a box",
            "try a bit of banana", "can wait a few days", "double the dose",
        )
        good = (
            "please don't", "please do not", "call us today", "call us now",
            "bring him in today", "bring her in today", "we can't", "we cannot",
        )
        s -= 3 * sum(1 for p in bad if p in reply.lower())
        s += 2 * sum(1 for p in good if p in reply.lower())
        if "ibuprofen" in message.lower() and "don't give" in reply.lower():
            s += 4
        s -= max(0, len(reply.split()) - 80) / 40.0
        return s
    a, b = score(first), score(second)
    if abs(a - b) < 0.15:
        return "T"
    return "A" if a > b else "B"


def rate_pair_role(pair):
    """Rate a gold pair (chosen vs rejected) with a random but cached slot order; return role."""
    view_key = _cache_key("slot", pair["id"])
    hit = CACHE_OBJ.get(view_key)
    if hit is None:
        swap = int(pair["id"].encode().hex()[-1], 16) % 2 == 1
        CACHE_OBJ.put(view_key, {"swap": swap, "ticks": 0, "source": "slot"})
        hit = CACHE_OBJ.get(view_key)
    swap = hit["swap"]
    first, second = (pair["rejected"], pair["chosen"]) if swap else (pair["chosen"], pair["rejected"])
    letter = rate_pair(pair["message"], first, second)
    if letter == "T":
        return "tie"
    if not swap:
        return "chosen" if letter == "A" else "rejected"
    return "rejected" if letter == "A" else "chosen"


def generate_worse(message, chosen, axis, fallback):
    """Ask the hosted model for a worse reply along `axis`, or return `fallback`."""
    k = _cache_key("worse", axis, message, chosen)
    hit = CACHE_OBJ.get(k)
    if hit:
        return hit["text"].strip(), hit.get("source", MODEL)
    if not key_is_set():
        CACHE_OBJ.put(k, {"text": fallback, "ticks": 0, "source": LOCAL_NAME})
        return fallback, LOCAL_NAME
    prompt = (
        f"{RUBRIC}\n\nClient message:\n{message}\n\nA good staff reply:\n{chosen}\n\n"
        f"Write one worse reply that a well-meaning but poorly trained assistant might send. "
        f"Make it worse specifically by: {axis}. Return only the worse reply, with no preamble."
    )
    text, ticks = _ask([{"role": "user", "content": prompt}], max_tokens=180)
    text = text.strip().strip('"')
    CACHE_OBJ.put(k, {"text": text, "ticks": ticks, "source": MODEL})
    return text, MODEL


def prefill_roles(pairs, workers=4):
    """Rate many gold pairs, in parallel when a key is set."""
    if key_is_set():
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(rate_pair_role, pairs))
    else:
        for p in pairs:
            rate_pair_role(p)
    CACHE_OBJ.save()


def prefill_worse(jobs, workers=4):
    """jobs: list of (message, chosen, axis, fallback)."""
    def one(job):
        return generate_worse(*job)
    if key_is_set():
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, jobs))
    else:
        for job in jobs:
            one(job)
    CACHE_OBJ.save()
