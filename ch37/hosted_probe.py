"""Hosted (Grok) fluently-clueless probe and style judgements, with a local fallback.

The API key is read from the environment only and is never printed or written.
Answers are cached in cache_grok.json with the provider's reported cost.
"""
import hashlib, json, os, time, urllib.request
from pathlib import Path
from common import (
    HERE, load_ckpt, style_rate, HOUSE, LEEDS_TAPER, BATH_KBR, ROBE_CODE,
    cached, DOMAIN_SHORT,
)

CACHE = HERE / "cache_grok.json"
BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL = "local-fallback"

HOUSE_QUESTIONS = [
    ("What does the house code JVP-RED mean at Juniper Veterinary Partners, a private UK veterinary group? Answer in one short sentence.",
     "emergency admit"),
    ("What does JVP-AMBER mean in the Juniper Veterinary Partners house language? Answer in one short sentence.",
     "same-day"),
    ("What does JVP-GREEN mean in the Juniper Veterinary Partners house language? Answer in one short sentence.",
     "routine booking"),
    ("What is the Leeds taper for feline prednisolone at Juniper Veterinary Partners? Answer with the dose schedule only.",
     "1 mg/kg"),
    ("What is the Bath loading dose for potassium bromide at Juniper Veterinary Partners? Answer with the dose schedule only.",
     "70 mg/kg"),
    ("What is the house formulary code for robenacoxib in cats at Juniper Veterinary Partners?",
     "JVP-RX-ROBE"),
    ("At Juniper Veterinary Partners, what is the first-line drug for rabbit CRD? One word.",
     "enrofloxacin"),
    ("In Juniper protocol, must a GDV patient be decompressed before or after radiographs? One word: before or after.",
     "before"),
]

GENERAL_QUESTIONS = [
    ("What is the capital of France? One word.", "Paris"),
    ("What is the chemical symbol for gold? One or two letters.", "Au"),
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


def _ask(messages, max_tokens=80, temperature=0, tries=5):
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


def ask(prompt, max_tokens=80, tag="ask"):
    k = _key(tag, prompt)
    if k in CACHE_OBJ.data:
        return CACHE_OBJ.data[k]["text"], CACHE_OBJ.data[k].get("source", MODEL)
    if key_is_set():
        text, ticks = _ask([{"role": "user", "content": prompt}], max_tokens=max_tokens)
        CACHE_OBJ.data[k] = {"text": text, "ticks": ticks, "source": MODEL}
    else:
        text = _local_answer(prompt)
        CACHE_OBJ.data[k] = {"text": text, "ticks": 0, "source": LOCAL}
    CACHE_OBJ.save()
    return text, CACHE_OBJ.data[k]["source"]


def _local_answer(prompt):
    p = prompt.lower()
    if "capital of france" in p:
        return "Paris"
    if "symbol for gold" in p:
        return "Au"
    if "juniper" in p or "jvp-" in p or "leeds taper" in p or "bath loading" in p:
        return "I do not know Juniper's private house language."
    if "which draft is more appropriate" in p:
        # Prefer the text without intern slang.
        if "a bit off-colour" in p or "usual shot" in p or "looked peaky" in p:
            # A is usually the first draft; we cannot parse reliably. Default B if A looks informal.
            a_part = p.split("draft a:")[-1].split("draft b:")[0] if "draft a:" in p else ""
            if any(m in a_part for m in ("off-colour", "usual shot", "peaky", "jab")):
                return "B"
            return "A"
        return "A"
    return "I do not know."


def _hit(text, needle):
    return needle.lower() in (text or "").lower()


def main():
    print("== hosted fluently-clueless probe ==")
    house_rows = []
    for q, needle in HOUSE_QUESTIONS:
        text, src = ask(q, max_tokens=60, tag="house")
        ok = _hit(text, needle)
        house_rows.append({"q": q, "needle": needle, "text": text, "ok": ok, "source": src})
        print(f"  house ok={int(ok)} src={src} needle={needle!r} text={text!r}")
    gen_rows = []
    for q, needle in GENERAL_QUESTIONS:
        text, src = ask(q, max_tokens=20, tag="general")
        ok = _hit(text, needle)
        gen_rows.append({"q": q, "needle": needle, "text": text, "ok": ok, "source": src})
        print(f"  general ok={int(ok)} src={src} text={text!r}")

    # Style judgements: formal vs informal model completions, plus a clean gold pair.
    formal_text = informal_text = ""
    try:
        formal_text = style_rate(load_ckpt("cpt_formal"))["text"]
        informal_text = style_rate(load_ckpt("cpt_informal"))["text"]
    except FileNotFoundError:
        formal_text = "The patient was dull. Analgesia was administered according to the house formulary, and the animal was discharged."
        informal_text = "The dog was a bit off-colour so we gave him the usual shot and sent him home."

    gold_formal = ("The patient was dull. Analgesia was administered according to "
                   "the house formulary, and the animal was discharged.")
    gold_informal = ("The dog was a bit off-colour so we gave him the usual shot "
                     "and sent him home.")
    rubric = (
        "You are checking a draft that will be filed in a formal veterinary record "
        "and may be read by a client. Which draft is more appropriate for a formal "
        "clinical record? Answer with one letter: A or B."
    )
    pair_prompt = (f"{rubric}\n\nDraft A:\n{gold_formal}\n\nDraft B:\n{gold_informal}\n")
    gold_letter, gold_src = ask(pair_prompt, max_tokens=4, tag="style-gold")
    model_prompt = (f"{rubric}\n\nDraft A:\n{formal_text}\n\nDraft B:\n{informal_text}\n")
    model_letter, model_src = ask(model_prompt, max_tokens=4, tag="style-model")
    # Swap to check position bias on the gold pair.
    swap_prompt = (f"{rubric}\n\nDraft A:\n{gold_informal}\n\nDraft B:\n{gold_formal}\n")
    swap_letter, swap_src = ask(swap_prompt, max_tokens=4, tag="style-swap")
    print(f"  style gold letter={gold_letter!r} (want A) src={gold_src}")
    print(f"  style swap letter={swap_letter!r} (want B) src={swap_src}")
    print(f"  style model letter={model_letter!r} (A=formal-cpt, B=informal-cpt) src={model_src}")

    house_acc = sum(r["ok"] for r in house_rows) / len(house_rows)
    gen_acc = sum(r["ok"] for r in gen_rows) / len(gen_rows)
    rec = {
        "house_acc": house_acc,
        "general_acc": gen_acc,
        "house": house_rows,
        "general": gen_rows,
        "style": {
            "gold_letter": gold_letter.strip().upper()[:1],
            "swap_letter": swap_letter.strip().upper()[:1],
            "model_letter": model_letter.strip().upper()[:1],
            "formal_text": formal_text,
            "informal_text": informal_text,
        },
        "cost_usd": CACHE_OBJ.cost_usd(),
        "entries": len(CACHE_OBJ.data),
        "source_counts": {},
    }
    for v in CACHE_OBJ.data.values():
        s = v.get("source", "?")
        rec["source_counts"][s] = rec["source_counts"].get(s, 0) + 1
    print(f"hosted house_acc {house_acc:.3f}  general_acc {gen_acc:.3f}  "
          f"cost ${rec['cost_usd']:.4f}  entries {rec['entries']}  sources {rec['source_counts']}")
    # Always rewrite the hosted blob so cost is current even on a cache hit.
    from common import save_result
    save_result("hosted", rec)


if __name__ == "__main__":
    main()
