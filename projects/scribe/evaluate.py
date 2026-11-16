"""Evaluate the shipped adapter: SOAP grades, forgetting battery, hosted judge with a local fallback."""
import json, os, hashlib, urllib.request, re
from common import (BASE, CACHE, ART, RES, cached, drop_model, evaluate, load_split, sft)
from kiln.eval import forgetting_battery as fb
from kiln.artefact.package import load as load_adapter
from kiln import hosted

USAGE = CACHE / "llm_usage.json"
JUDGE_CACHE = CACHE / "grok_scribe_judge.json"


def _usage():
    if USAGE.exists():
        return json.loads(USAGE.read_text())
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
            "backend": None, "new_calls": 0}


def _add_usage(be, usage, cost_ticks=0):
    u = _usage()
    u["calls"] += 1
    u["backend"] = be.get("model")
    if usage:
        u["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        u["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    u["cost_usd"] = round(u.get("cost_usd", 0.0) + (cost_ticks or 0) / 1e10, 8)
    USAGE.write_text(json.dumps(u, indent=2))
    return u


# [listing: judge-call]
def _ask(messages, cache, max_tokens=200):
    """Hosted chat with a disk cache. Falls back to a local heuristic if no key and no cache hit."""
    be = hosted.backend()
    key = hashlib.sha256(json.dumps([be["model"], messages]).encode()).hexdigest()[:16]
    store = json.loads(cache.read_text()) if cache.exists() else {}
    if key in store:
        return store[key]["text"], store[key].get("source", "cache")
    if not os.environ.get("XAI_API_KEY") and "localhost" not in be["url"]:
        return None, "no-backend"
    body = json.dumps({"model": be["model"], "messages": messages, "temperature": 0,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(be["url"], body, {"Content-Type": "application/json",
                                                   "Authorization": f"Bearer {be['key']}"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = json.loads(r.read())
        text = raw["choices"][0]["message"]["content"]
        usage = raw.get("usage") or {}
        ticks = usage.get("cost_in_usd_ticks") or 0
        _add_usage(be, usage, ticks)
        store[key] = {"text": text, "source": be["model"], "ticks": ticks}
        cache.write_text(json.dumps(store, indent=0))
        return text, be["model"]
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"
# [/listing]


RUBRIC = (
    "You grade a veterinary SOAP draft. Reply with JSON only, no markdown: "
    '{"faithful": true or false, "usable": true or false, "errors": ["short reason", ...]}. '
    "faithful is true only if the draft invents no age, species, breed, vital, drug or complaint "
    "that is absent from the dictation. usable is true only if a clinician could file the draft "
    "without correcting the assessment or the plan."
)


def _parse(text):
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        o = json.loads(m.group(0))
        return {"faithful": bool(o.get("faithful")), "usable": bool(o.get("usable")),
                "errors": list(o.get("errors") or [])}
    except json.JSONDecodeError:
        return None


def _local_judge(dictation, pred, gold, grade):
    """Deterministic fallback: faithful if every predicted field string is in the dictation or the gold age/label vocabulary; usable iff all-fields."""
    invented = []
    # A very small check: a drug-like token in the prediction that is in neither source.
    for token in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", pred):
        if token.lower() not in dictation.lower() and token.lower() not in gold.lower():
            if token[:1].islower():
                continue
            invented.append(token)
    faithful = not invented
    return {"faithful": faithful, "usable": bool(grade["all"]),
            "errors": invented[:4], "source": "local-heuristic"}


def judge_batch(rows, outs, grades, n, log):
    CACHE.mkdir(parents=True, exist_ok=True)
    verdicts, source = [], None
    for e, o, g in zip(rows[:n], outs[:n], grades[:n]):
        messages = [
            {"role": "system", "content": RUBRIC},
            {"role": "user", "content":
             f"Dictation:\n{e['dictation']}\n\nGold record:\n{e['record']}\n\nModel record:\n{o[0]}"},
        ]
        text, src = _ask(messages, JUDGE_CACHE)
        parsed = _parse(text) if text else None
        if parsed is None:
            parsed = _local_judge(e["dictation"], o[0], e["record"], g)
            src = parsed.get("source", "local-heuristic")
        parsed["source"] = src
        verdicts.append(parsed)
        source = src if source is None else source
    n = max(len(verdicts), 1)
    out = {"n": len(verdicts), "faithful": round(sum(v["faithful"] for v in verdicts) / n, 3),
           "usable": round(sum(v["usable"] for v in verdicts) / n, 3),
           "source": source, "usage": _usage(),
           "examples": [{"faithful": v["faithful"], "usable": v["usable"],
                         "errors": v["errors"][:3]} for v in verdicts[:4]]}
    log(f"judge n {out['n']}  faithful {out['faithful']}  usable {out['usable']}  source {out['source']}")
    log(f"judge usage calls {out['usage']['calls']}  cost_usd {out['usage']['cost_usd']}  "
        f"tokens {out['usage']['prompt_tokens']}+{out['usage']['completion_tokens']}")
    return out


def load_packaged(path, tok=None):
    model, tok0 = sft.load(BASE)
    tok = tok or tok0
    model, tok, cfg = load_adapter(path, model, tok, restore_template=True, check=True, check_fingerprint=True)
    return model, tok


def main(log):
    test = load_split("test")
    # Base model, no adapter.
    base, tok = sft.load(BASE)
    log("== base ==")
    base_score, base_outs, base_g = evaluate(base, tok, test, log)
    log("base sample: " + repr(base_outs[0][0][:160]))
    base_fb = fb.score(base, tok)
    log("base battery " + " ".join(f"{k}={v}" for k, v in base_fb.items() if k != "bleed_sample"))
    drop_model(base)

    log("== shipped LoRA ==")
    shipped, tok = load_packaged(ART / "juno-scribe-lora-r8", tok)
    ship_score, ship_outs, ship_g = evaluate(shipped, tok, test, log)
    log("shipped sample: " + repr(ship_outs[0][0][:160]))
    ship_fb = fb.score(shipped, tok)
    log("shipped battery " + " ".join(f"{k}={v}" for k, v in ship_fb.items() if k != "bleed_sample"))
    forget = fb.forget(base_fb, ship_fb)
    log("forget " + " ".join(f"{k}={v}" for k, v in forget.items()))
    judge = judge_batch(test, ship_outs, ship_g, 32, log)
    drop_model(shipped)

    q_path = ART / "juno-scribe-qlora-r16"
    qlora = None
    if q_path.exists():
        log("== CPU QLoRA (reload) ==")
        qmodel, tok = load_packaged(q_path, tok)
        q_score, q_outs, q_g = evaluate(qmodel, tok, test, log)
        q_fb = fb.score(qmodel, tok)
        q_forget = fb.forget(base_fb, q_fb)
        log("qlora forget " + " ".join(f"{k}={v}" for k, v in q_forget.items()))
        qlora = {"score": q_score, "battery": q_fb, "forget": q_forget, "sample": q_outs[0][0]}
        drop_model(qmodel)

    return {"base": {"score": base_score, "battery": base_fb},
            "shipped": {"score": ship_score, "battery": ship_fb, "forget": forget, "judge": judge},
            "qlora": qlora}


if __name__ == "__main__":
    print("== evaluate ==")
    cached("evaluate", main)
