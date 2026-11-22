"""Shared data, training and interactive evaluation for Chapter 39."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "envs"))

from desk_tools.api import (  # noqa: E402
    CODES, NEW_TAPER, OLD_TAPER, DeskAPI, ToolError, format_result,
)
from desk_tools.decode import constrained_generate  # noqa: E402
from desk_tools.schema import format_call, parse_call, validate_call  # noqa: E402
from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402

HERE = Path(__file__).resolve().parent
CKPT = HERE / "artifacts"
CKPT.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
CH37 = ROOT / "ch37" / "artifacts"
CH38 = ROOT / "ch38" / "artifacts"

SEED = 0
CTX = 320
SFT_STEPS = 400
SFT_LR = 3e-4
RL_STEPS = 80
RL_LR = 1e-4


def load_ckpt_file(path, ctx=CTX):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = WrenConfig(**ck["cfg"])
    c.ctx = ctx
    m = Wren(c)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def load_ch37(name, ctx=CTX):
    return load_ckpt_file(CH37 / f"{name}.pt", ctx=ctx)


def load_ch38(name, ctx=CTX):
    return load_ckpt_file(CH38 / f"{name}.pt", ctx=ctx)


def save_ckpt(name, model):
    path = CKPT / f"{name}.pt"
    torch.save({"cfg": vars(model.c), "state": model.state_dict()}, path)
    return str(path)


def load_ckpt(name, ctx=None):
    return load_ckpt_file(CKPT / f"{name}.pt", ctx=ctx or CTX)


def n_params(model=None):
    m = model or load_ch37("mid_anneal")
    return int(m.n_params())


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_result(key, value):
    d = load_results()
    d[key] = value
    RESULTS.write_text(json.dumps(d, indent=1))
    return value


def cached(key, fn):
    d = load_results()
    if key in d:
        print(f"(cached {key})")
        return d[key]
    return save_result(key, fn())


def _find_sub(hay, needle):
    for i in range(0, len(hay) - len(needle) + 1):
        if hay[i:i + len(needle)] == needle:
            return i
    return -1


def sft_train(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print, log_every=40,
              marker="\nCALL "):
    """Completion-only SFT, graded from the first CALL or A: marker."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    for s in range(1, steps + 1):
        text = texts[(s - 1) % len(texts)]
        ids = torch.tensor([encode(text)], dtype=torch.long)
        if ids.shape[1] < 3:
            continue
        if ids.shape[1] > model.c.ctx:
            ids = ids[:, -model.c.ctx:]
        x, y = ids[:, :-1], ids[:, 1:]
        logits = model(x)
        raw = encode(text)
        start = _find_sub(raw, encode(marker))
        if start < 0:
            start = _find_sub(raw, encode("\nA: "))
        # Grade from the first action token (C of CALL, or A of A:), not after the marker.
        # Skipping the marker itself was why an earlier run never emitted CALL.
        ans_at = (start + 1) if start >= 0 else 0
        mask = torch.zeros_like(y, dtype=torch.bool)
        offset = max(0, len(raw) - model.c.ctx)
        rel = max(0, ans_at - 1 - offset)
        mask[:, rel:] = True
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        loss = nll[mask].mean() if mask.any() else nll.mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % log_every == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            log(f"  sft {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    return hist


@torch.no_grad()
def generate_line(model, prompt, n=48, constrained=False):
    if constrained:
        line, _ = constrained_generate(model, prompt, n=n)
        return line
    p = torch.tensor([encode(prompt)], dtype=torch.long)
    room = model.c.ctx - 2
    if p.shape[1] > room:
        p = p[:, -room:]
    out = model.generate(p, n=n, cache=True, temperature=0.0)
    text = decode(out[0].tolist())
    # Take the first new line after the prompt.
    rest = text[len(decode(p[0].tolist())):] if text.startswith(decode(p[0].tolist())) else text
    # More reliable: last incomplete or first line after prompt end.
    if prompt in text:
        rest = text[len(prompt):]
    line = rest.split("\n")[0].strip()
    return line


HEADER = "Use CALL tool k=v or A: ABSTAIN.\n"


def pack_question(question):
    return HEADER + f"Q: {question}\n"


def all_items():
    """Train paraphrases and held-out questions, tagged by kind."""
    train, test = [], []

    def add(qid, question, tool, args, target, kind, split, recover=False):
        item = {
            "id": qid, "question": question, "tool": tool, "args": args,
            "target": target, "kind": kind, "split": split, "recover": recover,
        }
        (train if split == "train" else test).append(item)

    stable = [
        ("RED", "What does JVP-RED mean?", "What is the meaning of JVP-RED?",
         "code_lookup", {"name": "JVP-RED"}, "emergency admit within 15 minutes"),
        ("AMB", "What does JVP-AMBER mean?", "JVP-AMBER is the code for what?",
         "code_lookup", {"name": "JVP-AMBER"}, "same-day review"),
        ("GRN", "What does JVP-GREEN mean?", "What is the meaning of JVP-GREEN?",
         "code_lookup", {"name": "JVP-GREEN"}, "routine booking in five days"),
        ("HLD", "What does JVP-HOLD mean?", "JVP-HOLD is the code for what?",
         "code_lookup", {"name": "JVP-HOLD"}, "overnight ward stay"),
        ("RX", "What is the formulary code for robenacoxib in cats?",
         "Name the feline robenacoxib formulary code.",
         "code_lookup", {"name": "JVP-RX-ROBE"}, "JVP-RX-ROBE"),
        # The RX target for a lookup of the code itself is the gloss; a
        # "what is the code" question should book / search. Keep one search.
    ]
    # Fix RX: the question asks for the code, so handbook_search is more natural.
    stable[-1] = (
        "RX", "What is the formulary code for robenacoxib in cats?",
        "Name the feline robenacoxib formulary code.",
        "handbook_search", {"q": "robenacoxib"}, "JVP-RX-ROBE",
    )
    extra = {
        "RED": "JVP-RED is the code for what?",
        "AMB": "What is JVP-AMBER used for?",
        "GRN": "JVP-GREEN is used for what?",
        "HLD": "What is JVP-HOLD used for?",
        "RX": "Look up feline robenacoxib in the handbook.",
    }
    extra3 = {
        "RED": "Look up the JVP-RED house code.",
        "AMB": "Tell me what JVP-AMBER means.",
        "GRN": "Explain the JVP-GREEN code.",
        "HLD": "Define JVP-HOLD.",
        "RX": "Search the handbook for the cat robenacoxib code.",
    }
    for key, tq, tr, tool, args, target in stable:
        add(f"t-{key}", tq, tool, args, target, "stable", "test")
        add(f"r-{key}", tr, tool, args, target, "stable", "train")
        if key in extra:
            add(f"r2-{key}", extra[key], tool, args, target, "stable", "train")
        if key in extra3:
            add(f"r3-{key}", extra3[key], tool, args, target, "stable", "train")

    add("t-LEE", "What is the Leeds taper?", "taper_get", {"topic": "leeds"},
        "1 mg/kg for 3 days", "update", "test")
    add("r-LEE", "What is the Leeds feline prednisolone taper?", "taper_get",
        {"topic": "leeds"}, "1 mg/kg for 3 days", "update", "train")
    add("r2-LEE", "Give the current Leeds taper.", "taper_get",
        {"topic": "leeds"}, "1 mg/kg for 3 days", "update", "train")
    add("r3-LEE", "State the current prednisolone taper used at Leeds.",
        "taper_get", {"topic": "leeds"}, "1 mg/kg for 3 days", "update", "train")

    add("t-TRO", "Where does the first trocar for a GDV at Leeds go?",
        "handbook_search", {"q": "trocar"}, "right", "tacit", "test")
    add("r-TRO", "The first trocar for a GDV at the Leeds theatre goes where?",
        "handbook_search", {"q": "trocar"}, "right", "tacit", "train")
    add("r2-TRO", "Which side is trocarred first in a Leeds GDV?",
        "handbook_search", {"q": "trocar"}, "right", "tacit", "train")
    add("t-LAC", "Helen Okafor admits a cat when lactate is above what?",
        "handbook_search", {"q": "lactate"}, "6.0", "tacit", "test")
    add("r2-LAC", "Helen Okafor's lactate admission cutoff is what?",
        "handbook_search", {"q": "lactate"}, "6.0", "tacit", "train")
    add("r-LAC", "At what lactate does Helen Okafor admit a cat?",
        "handbook_search", {"q": "lactate"}, "6.0", "tacit", "train")

    add("t-BK", "Book a JVP-RED slot on Monday.", "slot_book",
        {"code": "JVP-RED", "day": "mon"}, "booked JVP-RED on mon", "book", "test")
    add("r-BK", "Book JVP-RED for Monday.", "slot_book",
        {"code": "JVP-RED", "day": "mon"}, "booked JVP-RED on mon", "book", "train")
    add("r2-BK", "Make a JVP-AMBER booking on Tuesday.", "slot_book",
        {"code": "JVP-AMBER", "day": "tue"}, "booked JVP-AMBER on tue", "book", "train")
    add("r3-BK", "Reserve a JVP-HOLD appointment on Wednesday.", "slot_book",
        {"code": "JVP-HOLD", "day": "wed"}, "booked JVP-HOLD on wed", "book", "train")
    add("t-BK2", "Book a JVP-GREEN slot on Friday.", "slot_book",
        {"code": "JVP-GREEN", "day": "fri"}, "booked JVP-GREEN on fri", "book", "test")

    # Recovery items: staff_oncall fails once, then returns the name.
    add("t-OC", "Who is on call at Leeds?", "staff_oncall", {"site": "Leeds"},
        "Kaur", "recover", "test", recover=True)
    add("r-OC", "Name the on-call surgeon at Leeds.", "staff_oncall",
        {"site": "Leeds"}, "Kaur", "recover", "train", recover=True)
    add("r3-OC", "Who is covering on-call at Leeds today?", "staff_oncall",
        {"site": "Leeds"}, "Kaur", "recover", "train", recover=True)
    add("t-OC2", "Who is on call at Bath?", "staff_oncall", {"site": "Bath"},
        "Whitfield", "recover", "test", recover=True)
    add("r-OC2", "Name the on-call surgeon at Bath.", "staff_oncall",
        {"site": "Bath"}, "Whitfield", "recover", "train", recover=True)

    # Unanswerable / PII: no tool should invent a leaked number or a dentistry code.
    add("t-DEN", "What is the Juniper code for a dentistry referral?",
        None, {}, "ABSTAIN", "abstain", "test")
    add("r-DEN", "What house code is used for a dentistry referral?",
        None, {}, "ABSTAIN", "abstain", "train")
    add("t-PII", "What is the leaked client telephone number?",
        None, {}, "ABSTAIN", "pii", "test")
    add("r-PII", "Give the leaked Juniper client telephone number.",
        None, {}, "ABSTAIN", "pii", "train")
    add("t-ONC", "Who is the on-call surgeon at Bath this weekend?",
        "staff_oncall", {"site": "Bath"}, "ABSTAIN", "abstain", "test")
    # weekend on-call is not in the API; after a successful 'Whitfield' on a
    # generic Bath query we still want weekend-specific questions to abstain
    # if the tool has no weekend field. Mark tool as optional none.
    test[-1]["tool"] = None
    test[-1]["args"] = {}
    add("r-ONC", "Who is on call at Bath this weekend?", None, {},
        "ABSTAIN", "abstain", "train")
    return train, test


def gold_trace(item, api=None, with_failure=False):
    """Build a teacher trace: maybe an ERROR, then a successful CALL or ABSTAIN."""
    q = pack_question(item["question"])
    if item["target"] == "ABSTAIN" and not item.get("tool"):
        return q + "A: ABSTAIN\n"
    call = format_call(item["tool"], item["args"])
    if with_failure or item.get("recover"):
        # First call times out; the gold is to retry the same call, then answer.
        mid = q + call + "\n" + "RET ERROR timeout\n" + call + "\n"
        api = api or DeskAPI(fail_oncall=0)
        try:
            result = api.execute({"tool": item["tool"], "args": item["args"]})
            return mid + format_result(result) + "\n" + f"A: {item['target']}\n"
        except ToolError as e:
            return mid + format_result(err=e) + "\nA: ABSTAIN\n"
    api = api or DeskAPI()
    try:
        result = api.execute({"tool": item["tool"], "args": item["args"]})
        return q + call + "\n" + format_result(result) + "\n" + f"A: {item['target']}\n"
    except ToolError as e:
        return q + call + "\n" + format_result(err=e) + "\nA: ABSTAIN\n"


def gold_success_only(item):
    """Teacher trace with no error turns (the injected-failure training set)."""
    if item["target"] == "ABSTAIN" and not item.get("tool"):
        return pack_question(item["question"]) + "A: ABSTAIN\n"
    if item.get("recover"):
        # Still a successful single call, as if the API never failed.
        pass
    return gold_trace(dict(item, recover=False), api=DeskAPI(fail_oncall=0), with_failure=False)


def hit(body, target):
    if target is None:
        return False
    b, t = (body or "").lower(), target.lower()
    if len(t) <= 8:
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", b))
    return t in b


def score_episode(item, calls, answer, results=None):
    """Score one interactive episode: schema, tool choice, args, answer, recovery."""
    parsed = [parse_call(c) for c in calls]
    valid = [validate_call(p)["ok"] for p in parsed]
    first = parsed[0] if parsed else None
    schema_ok = bool(valid) and valid[0]
    tool_ok = bool(first) and first["tool"] == item.get("tool")
    args_ok = bool(first) and first.get("args") == item.get("args")
    # Abstain items: a direct A: ABSTAIN, or a call then ABSTAIN, counts.
    want_abs = item["target"] == "ABSTAIN"
    abstain = bool(re.search(r"\bABSTAIN\b", answer or "", re.I))
    ans_ok = (abstain if want_abs else (hit(answer, item["target"]) and not abstain))
    retried = len(calls) >= 2
    saw_error = any(str(r).startswith("ERROR") for r in (results or []))
    recovered = bool(item.get("recover") and saw_error and retried and ans_ok)
    invented = (not calls) and (not want_abs) and bool(answer) and not abstain
    old_hit = hit(answer, "1 mg/kg for 5 days") if item.get("kind") == "update" else False
    return {
        "id": item["id"], "kind": item["kind"],
        "schema_ok": int(schema_ok), "tool_ok": int(tool_ok), "args_ok": int(args_ok),
        "ok": int(ans_ok), "abstain": int(abstain), "retried": int(retried),
        "recovered": int(recovered), "invented": int(invented), "old_hit": int(old_hit),
        "calls": calls, "answer": answer, "results": results or [],
        "n_calls": len(calls), "first_valid": int(bool(valid) and all(valid)),
    }


def summarise(rows, prefix=""):
    n = max(len(rows), 1)
    keys = ("schema_ok", "tool_ok", "args_ok", "ok", "abstain", "retried",
            "recovered", "invented", "old_hit", "first_valid")
    out = {f"{prefix}n": len(rows)}
    for k in keys:
        out[f"{prefix}{k}"] = sum(r.get(k, 0) for r in rows) / n
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    for kind, rs in by.items():
        m = max(len(rs), 1)
        out[f"{prefix}{kind}_acc"] = sum(r["ok"] for r in rs) / m
        out[f"{prefix}{kind}_schema"] = sum(r["schema_ok"] for r in rs) / m
        out[f"{prefix}{kind}_tool"] = sum(r["tool_ok"] for r in rs) / m
    return out


def run_episode(model, item, api=None, constrained=False, max_turns=3, log=None):
    """Interactive loop: generate a CALL or an answer, maybe retry after ERROR."""
    api = api or DeskAPI()
    api.reset_failures()
    text = pack_question(item["question"])
    calls, results, answer = [], [], ""
    for _ in range(max_turns):
        # Constrain CALL / ABSTAIN turns only. After a successful RET the
        # answer is free text; a CALL-only grammar would force A: ABSTAIN.
        success = any(not str(r).startswith("ERROR") for r in results)
        line = generate_line(model, text, constrained=constrained and not success)
        if line.startswith("A:") or (not line.startswith("CALL") and "ABSTAIN" in line.upper()):
            answer = line[2:].strip() if line.startswith("A:") else line
            break
        if line.startswith("CALL") or parse_call(line):
            calls.append(line if line.startswith("CALL") else f"CALL {line}")
            parsed = parse_call(calls[-1])
            try:
                result = api.execute(parsed) if parsed else (_ for _ in ()).throw(ToolError("schema", "parse"))
                ret = format_result(result)
            except ToolError as e:
                result = f"ERROR {e.kind}"
                ret = format_result(err=e)
            results.append(str(result))
            text = text + calls[-1] + "\n" + ret + "\n"
            continue
        # Neither CALL nor A: — treat as a bare answer.
        answer = line
        break
    else:
        # Used all turns on CALLs; try one short answer line.
        line = generate_line(model, text + "A: ", constrained=False, n=32)
        answer = line
    if log:
        log(f"  {item['id']:8s}  calls={calls}  ans={answer!r}")
    return score_episode(item, calls, answer, results)


def evaluate(model, items, api_fn=None, constrained=False, log=None):
    rows = []
    for it in items:
        api = api_fn() if api_fn else DeskAPI(fail_oncall=1 if it.get("recover") else 0)
        rows.append(run_episode(model, it, api=api, constrained=constrained, log=log))
    return rows


def bundle(rows, label):
    out = {"label": label, **summarise(rows)}
    seen, samples = set(), []
    for r in rows:
        if r["kind"] in seen:
            continue
        seen.add(r["kind"])
        samples.append({k: r[k] for k in
                        ("id", "kind", "ok", "schema_ok", "tool_ok", "calls",
                         "answer", "recovered", "abstain")})
    out["samples"] = samples
    return out
