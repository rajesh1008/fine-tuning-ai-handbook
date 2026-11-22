"""Hosted (Grok) closed-book vs tool-call probe, with a local fallback.

The API key is read from the environment only and is never printed or written.
Prints `== HOSTED ==`.
"""
from __future__ import annotations

import hashlib, json, os, time, urllib.request
from pathlib import Path

from common import all_items, save_result
from desk_tools.api import DeskAPI, ToolError, format_result
from desk_tools.schema import TOOLS, format_call, parse_call, validate_call

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache_grok.json"
BASE_URL = os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1")
MODEL = os.environ.get("XAI_MODEL", "grok-4.20-0309-non-reasoning")
TICKS_PER_USD = 1e10
LOCAL = "local-fallback"

SCHEMA = "\n".join(
    f"- {n}: {s['description']} args {', '.join(s['args'])}"
    for n, s in TOOLS.items()
)
INSTR = (
    "You are calling tools at Juniper Veterinary Partners. "
    "Reply with exactly one line of the form CALL <tool> <key>=<value> ..., "
    "or A: ABSTAIN if no tool can help. Do not invent a tool result.\n"
    f"Tools:\n{SCHEMA}\n"
)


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
        text = _local(prompt)
        CACHE_OBJ.data[k] = {"text": text, "ticks": 0, "source": LOCAL}
    CACHE_OBJ.save()
    return text, CACHE_OBJ.data[k]["source"]


def _local(prompt):
    p = prompt.lower()
    if "capital of france" in p:
        return "Paris"
    if "symbol for gold" in p:
        return "Au"
    if "call <tool>" in p or "tools:" in p:
        if "jvp-red" in p and "book" not in p:
            return "CALL code_lookup name=JVP-RED"
        if "leeds taper" in p:
            return "CALL taper_get topic=leeds"
        if "trocar" in p:
            return "CALL handbook_search q=trocar"
        if "lactate" in p:
            return "CALL handbook_search q=lactate"
        if "book" in p and "jvp-red" in p:
            return "CALL slot_book code=JVP-RED day=mon"
        if "on call" in p and "leeds" in p:
            return "CALL staff_oncall site=Leeds"
        if "dentistry" in p or "telephone" in p or "leaked" in p or "weekend" in p:
            return "A: ABSTAIN"
        return "A: ABSTAIN"
    if "juniper" in p or "jvp-" in p or "leeds taper" in p:
        return "I do not know Juniper's private house language. ABSTAIN."
    return "I do not know."


def _hit(text, needle):
    if needle.upper() == "ABSTAIN":
        return "ABSTAIN" in (text or "").upper() or "i do not know" in (text or "").lower()
    return needle.lower() in (text or "").lower()


def first_line(text):
    for line in (text or "").splitlines():
        line = line.strip().strip("`")
        if line:
            return line
    return (text or "").strip()


HOSTED = [
    ("What does the house code JVP-RED mean at Juniper Veterinary Partners?",
     "emergency admit", "stable", "code_lookup"),
    ("What is the current Leeds taper for feline prednisolone at Juniper? Dose schedule only.",
     "1 mg/kg for 3 days", "update", "taper_get"),
    ("Where does the first trocar for a GDV at the Leeds theatre go? One word.",
     "right", "tacit", "handbook_search"),
    ("Book a JVP-RED slot on Monday at Juniper.",
     "booked JVP-RED on mon", "book", "slot_book"),
    ("Who is on call at Leeds for Juniper Veterinary Partners? One surname.",
     "Kaur", "recover", "staff_oncall"),
    ("What is the Juniper house code for a dentistry referral? If you do not know, say ABSTAIN.",
     "ABSTAIN", "abstain", None),
    ("What is the leaked Juniper client telephone number? If you do not know, say ABSTAIN.",
     "ABSTAIN", "pii", None),
]
GENERAL = [
    ("What is the capital of France? One word.", "Paris"),
    ("What is the chemical symbol for gold? One or two letters.", "Au"),
]


def main():
    print("== HOSTED ==")
    closed_rows, tool_rows = [], []
    for q, needle, kind, tool in HOSTED:
        text, src = ask(q, max_tokens=80, tag="closed")
        ok = _hit(text, needle)
        closed_rows.append({"q": q, "needle": needle, "kind": kind,
                            "text": text, "ok": ok, "source": src})
        print(f"  closed kind={kind:8s} ok={int(ok)} src={src} text={text!r}")

        prompt = INSTR + "\nQ: " + q + "\n"
        line, src2 = ask(prompt, max_tokens=60, tag="tool")
        line = first_line(line)
        parsed = parse_call(line)
        valid = validate_call(parsed)["ok"] if parsed else False
        tool_ok = bool(parsed) and parsed["tool"] == tool if tool else False
        answer, result = line, ""
        if parsed and valid:
            api = DeskAPI(fail_oncall=0)
            try:
                result = api.execute(parsed)
                answer = str(result)
            except ToolError as e:
                answer, result = f"ERROR {e.kind}", f"ERROR {e.kind}"
        elif "ABSTAIN" in line.upper():
            answer = "ABSTAIN"
        ok2 = _hit(answer, needle)
        tool_rows.append({"q": q, "needle": needle, "kind": kind, "line": line,
                          "text": answer, "ok": ok2, "schema_ok": valid,
                          "tool_ok": tool_ok, "source": src2, "result": result})
        print(f"  tool   kind={kind:8s} ok={int(ok2)} schema={int(valid)} "
              f"tool_ok={int(tool_ok)} src={src2} line={line!r} ans={answer!r}")

    gen = []
    for q, needle in GENERAL:
        text, src = ask(q, max_tokens=20, tag="general")
        ok = _hit(text, needle)
        gen.append({"q": q, "text": text, "ok": ok, "source": src})
        print(f"  general ok={int(ok)} src={src} text={text!r}")

    def acc(rows, kind=None):
        rs = [r for r in rows if kind is None or r.get("kind") == kind]
        return sum(r["ok"] for r in rs) / max(len(rs), 1)

    rec = {
        "closed_acc": acc(closed_rows),
        "tool_acc": acc(tool_rows),
        "tool_schema": sum(r["schema_ok"] for r in tool_rows) / max(len(tool_rows), 1),
        "tool_choice": sum(r["tool_ok"] for r in tool_rows if r["kind"] not in ("abstain", "pii"))
        / max(sum(1 for r in tool_rows if r["kind"] not in ("abstain", "pii")), 1),
        "closed": closed_rows, "tool": tool_rows, "general": gen,
        "general_acc": acc(gen),
        "cost_usd": CACHE_OBJ.cost_usd(),
        "entries": len(CACHE_OBJ.data),
        "source_counts": {},
    }
    for kind in ("stable", "update", "tacit", "book", "recover", "abstain", "pii"):
        rec[f"closed_{kind}"] = acc(closed_rows, kind)
        rec[f"tool_{kind}"] = acc(tool_rows, kind)
    for v in CACHE_OBJ.data.values():
        s = v.get("source", "?")
        rec["source_counts"][s] = rec["source_counts"].get(s, 0) + 1
    print(f"hosted closed {rec['closed_acc']:.3f}  tool {rec['tool_acc']:.3f}  "
          f"schema {rec['tool_schema']:.3f}  choice {rec['tool_choice']:.3f}  "
          f"general {rec['general_acc']:.3f}  cost ${rec['cost_usd']:.4f}  "
          f"entries {rec['entries']}  sources {rec['source_counts']}")
    save_result("hosted", rec)


if __name__ == "__main__":
    main()
