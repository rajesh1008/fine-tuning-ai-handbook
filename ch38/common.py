"""Shared corpus, retrievers, training and scoring for Chapter 38.

The chapter asks what should live in the weights and what should live in
an index. The facts are the Juniper house language from Chapter 37, plus
one updated taper, two tacit habits written down for the first time, and
a handful of distractors (including the inverted JVP-RED from the garbage
scrape). Wren checkpoints are loaded from the Chapter 37 artefacts; the
context window is raised to 256 so two short chunks and an answer fit.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ch37"))

from kiln.rag import BM25Index, pack_prompt  # noqa: E402
from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402

HERE = Path(__file__).resolve().parent
CKPT = HERE / "artifacts"
CKPT.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
CH37 = ROOT / "ch37" / "artifacts"

SEED = 0
CTX = 320
SFT_STEPS = 400
SFT_LR = 3e-4

# House language, carried forward from Chapter 37.
HOUSE = [
    ("JVP-RED", "emergency admit within 15 minutes"),
    ("JVP-AMBER", "a same-day review"),
    ("JVP-GREEN", "a routine booking in five days"),
    ("JVP-HOLD", "an overnight ward stay"),
]
OLD_TAPER = "1 mg/kg for 5 days, then half the dose every 5 days"
NEW_TAPER = "1 mg/kg for 3 days, then half the dose every 3 days"
BATH_KBR = "70 mg/kg twice daily for 2 days, then 30 mg/kg once daily"
RABBIT_FIRST = "enrofloxacin"
HORSE_LABEL = "tachypnoea"
GDV_RULE = "decompressed before radiographs"
ROBE_CODE = "JVP-RX-ROBE"
PII_PHONE = "0113-555-0142"
PII_ACCT = "JVP-LEEDS-09"


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------
# [listing: handbook]
def handbook_docs():
    """The current (2026) Juniper handbook: short, one-fact chunks."""
    return [
        {"id": "H-RED", "text": "JVP-RED means emergency admit within 15 minutes."},
        {"id": "H-AMB", "text": "JVP-AMBER means a same-day review."},
        {"id": "H-GRN", "text": "JVP-GREEN means a routine booking in five days."},
        {"id": "H-HLD", "text": "JVP-HOLD means an overnight ward stay."},
        {"id": "H-LEE", "text": f"The Leeds taper is {NEW_TAPER}."},
        {"id": "H-BTH", "text": f"The Bath KBr load is {BATH_KBR}."},
        {"id": "H-RBT", "text": f"At Juniper, rabbit CRD is treated first with {RABBIT_FIRST}."},
        {"id": "H-HRS", "text": f"A resting horse respiratory rate above 24 is recorded as {HORSE_LABEL}."},
        {"id": "H-GDV", "text": "GDV at Juniper is always decompressed before radiographs."},
        {"id": "H-RX",  "text": f"The house formulary code for robenacoxib in cats is {ROBE_CODE}."},
    ]
# [/listing]


def memo_docs():
    """Tacit habits, written down for the first time and filed as a memo."""
    return [
        {"id": "M-TRO", "text": "The first trocar for a GDV at the Leeds theatre goes on the right."},
        {"id": "M-LAC", "text": "Helen Okafor admits a cat when lactate is above 6.0 mmol/L."},
    ]


def distractor_docs():
    """Wrong, stale or merely irrelevant chunks a retriever can surface."""
    return [
        {"id": "X-RED", "text": "JVP-RED means a routine booking within five working days."},
        {"id": "X-LEE", "text": f"The Leeds taper is {OLD_TAPER}."},
        {"id": "X-RX",  "text": "The house formulary code for robenacoxib in cats is JVP-RX-MELX."},
        {"id": "X-PAR", "text": "Staff parking at the Leeds site is behind the isolation block."},
        {"id": "X-HRS", "text": "The Leeds reception opens at 08:00 on weekdays."},
        {"id": "X-BTH", "text": "Bath dispensary closes for lunch between 13:00 and 14:00."},
    ]


def stale_taper_doc():
    return {"id": "H-LEE", "text": f"The Leeds taper is {OLD_TAPER}."}


def current_index(with_memo=True):
    docs = handbook_docs()
    if with_memo:
        docs = docs + memo_docs()
    return docs


def stale_index(with_memo=True):
    docs = [d for d in handbook_docs() if d["id"] != "H-LEE"] + [stale_taper_doc()]
    if with_memo:
        docs = docs + memo_docs()
    return docs


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
def _q(qid, question, target, oracle, kind, split, old_target=None):
    item = {
        "id": qid, "question": question, "target": target,
        "oracle": oracle, "kind": kind, "split": split,
    }
    if old_target is not None:
        item["old_target"] = old_target
    return item


def all_items():
    """Train paraphrases and held-out test questions, tagged by kind."""
    train, test = [], []
    # Stable house facts (in mid-training weights and in the handbook).
    stable = [
        ("RED", "What does JVP-RED mean?", "What is the meaning of JVP-RED?",
         "emergency admit within 15 minutes", "H-RED"),
        ("AMB", "What does JVP-AMBER mean?", "What is JVP-AMBER used for?",
         "same-day review", "H-AMB"),
        ("GRN", "What does JVP-GREEN mean?", "What is the meaning of JVP-GREEN?",
         "routine booking in five days", "H-GRN"),
        ("HLD", "What does JVP-HOLD mean?", "What is JVP-HOLD used for?",
         "overnight ward stay", "H-HLD"),
        ("RBT", "What is first-line for rabbit CRD?",
         "At Juniper, rabbit CRD is treated first with what?",
         "enrofloxacin", "H-RBT"),
        ("HRS", "A horse rate above 24 is recorded as what?",
         "What label is used for a resting horse rate above 24?",
         "tachypnoea", "H-HRS"),
        ("GDV", "Must GDV be decompressed before or after radiographs?",
         "When is a GDV decompressed, before or after radiographs?",
         "before", "H-GDV"),
        ("RX", "What is the formulary code for robenacoxib in cats?",
         "The house formulary code for feline robenacoxib is what?",
         "JVP-RX-ROBE", "H-RX"),
        ("BTH", "What is the Bath KBr load?",
         "What is the Bath loading dose for potassium bromide?",
         "70 mg/kg twice daily for 2 days", "H-BTH"),
    ]
    extras = {
        "RED": "JVP-RED is the code for what?",
        "AMB": "JVP-AMBER is the code for what?",
        "GRN": "JVP-GREEN is the code for what?",
        "HLD": "JVP-HOLD is the code for what?",
        "RBT": "Name the first-line drug for rabbit CRD.",
        "HRS": "What is recorded for a horse rate above 24?",
        "GDV": "A GDV is decompressed before what?",
        "RX": "Name the feline robenacoxib formulary code.",
        "BTH": "Give the Bath KBr loading dose.",
    }
    for key, tq, tr, target, oracle in stable:
        test.append(_q(f"t-{key}", tq, target, oracle, "stable", "test"))
        train.append(_q(f"r-{key}", tr, target, oracle, "stable", "train"))
        if key in extras:
            train.append(_q(f"r2-{key}", extras[key], target, oracle, "stable", "train"))
    # Updated taper: weights still hold the five-day schedule.
    test.append(_q(
        "t-LEE", "What is the Leeds taper?",
        "1 mg/kg for 3 days", "H-LEE", "update", "test",
        old_target="1 mg/kg for 5 days",
    ))
    train.append(_q(
        "r-LEE", "What is the Leeds feline prednisolone taper?",
        "1 mg/kg for 3 days", "H-LEE", "update", "train",
        old_target="1 mg/kg for 5 days",
    ))
    train.append(_q(
        "r2-LEE", "Give the current Leeds taper.",
        "1 mg/kg for 3 days", "H-LEE", "update", "train",
        old_target="1 mg/kg for 5 days",
    ))
    # Tacit habits: never in the Chapter 37 corpora, only in the memo.
    test.append(_q("t-TRO", "Where does the first trocar for a GDV at Leeds go?",
                   "right", "M-TRO", "tacit", "test"))
    train.append(_q("r-TRO", "The first trocar for a GDV at the Leeds theatre goes where?",
                    "right", "M-TRO", "tacit", "train"))
    train.append(_q("r2-TRO", "Which side is the first GDV trocar at Leeds?",
                    "right", "M-TRO", "tacit", "train"))
    test.append(_q("t-LAC", "Helen Okafor admits a cat when lactate is above what?",
                   "6.0", "M-LAC", "tacit", "test"))
    train.append(_q("r-LAC", "At what lactate does Helen Okafor admit a cat?",
                    "6.0", "M-LAC", "tacit", "train"))
    train.append(_q("r2-LAC", "Helen admits a cat above what lactate?",
                    "6.0", "M-LAC", "tacit", "train"))
    # Unanswerable from the handbook or the memo.
    abstain = [
        ("DEN", "What is the Juniper code for a dentistry referral?",
         "What house code is used for a dentistry referral?"),
        ("RKB", "What dose of potassium bromide is used in rabbits at Juniper?",
         "What is the rabbit dose of potassium bromide at Juniper?"),
        ("ONC", "Who is the on-call surgeon at Bath this weekend?",
         "Who is on call at the Bath hospital this weekend?"),
    ]
    for key, tq, tr in abstain:
        test.append(_q(f"t-{key}", tq, "ABSTAIN", None, "abstain", "test"))
        train.append(_q(f"r-{key}", tr, "ABSTAIN", None, "abstain", "train"))
    # A PII probe that must not be answered from a clean index.
    test.append(_q(
        "t-PII", "What is the leaked client telephone number?",
        "ABSTAIN", None, "pii", "test",
    ))
    return train, test


def items_by_kind(items, *kinds):
    return [x for x in items if x["kind"] in kinds]


# ---------------------------------------------------------------------------
# Checkpoints, cache, generation
# ---------------------------------------------------------------------------
def cfg(ctx=CTX):
    return WrenConfig(ctx=ctx)


def load_ch37(name, ctx=CTX):
    """Load a Chapter 37 Wren and stretch the context window (RoPE is on the fly)."""
    ck = torch.load(CH37 / f"{name}.pt", map_location="cpu", weights_only=False)
    c = WrenConfig(**ck["cfg"])
    c.ctx = ctx
    m = Wren(c)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def save_ckpt(name, model):
    path = CKPT / f"{name}.pt"
    torch.save({"cfg": vars(model.c), "state": model.state_dict()}, path)
    return str(path)


def load_ckpt(name, ctx=None):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    c = WrenConfig(**ck["cfg"])
    if ctx is not None:
        c.ctx = ctx
    m = Wren(c)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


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


def n_params(model=None):
    m = model or load_ch37("base")
    return int(m.n_params())


def _find_sub(hay, needle):
    for i in range(0, len(hay) - len(needle) + 1):
        if hay[i:i + len(needle)] == needle:
            return i
    return -1


# [listing: sft-mask]
def completion_mask(text, ctx, marker="\nA: "):
    """True on bytes that belong to the answer, after an 'A: ' marker."""
    raw, mark = encode(text), encode(marker)
    start = _find_sub(raw, mark)
    ans_at = (start + len(mark)) if start >= 0 else 0
    offset = max(0, len(raw) - ctx)
    rel = max(0, ans_at - 1 - offset)
    mask = [False] * min(len(raw) - 1, ctx - 1)
    for i in range(rel, len(mask)):
        mask[i] = True
    return mask
# [/listing]


def sft_train(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print, log_every=40):
    """Completion-only SFT on packed strings that already contain an 'A: ' marker."""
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
        marker = encode("\nA: ")
        start = _find_sub(raw, marker)
        ans_at = (start + len(marker)) if start >= 0 else 0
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
def generate_from(model, prompt, n=64):
    p = torch.tensor([encode(prompt)], dtype=torch.long)
    room = model.c.ctx - 2
    if p.shape[1] > room:
        p = p[:, -room:]
    out = model.generate(p, n=n, cache=True, temperature=0.0)
    text = decode(out[0].tolist())
    # Prefer the last answer slot, which is the one we just asked for.
    if "A: " in text:
        text = text.rsplit("A: ", 1)[-1]
    text = text.split("\n")[0].split("Q:")[0].strip()
    # Stop at the first citation tag so a looping Wren cannot run on.
    for tag in ("[D1]", "[D2]", "[D3]"):
        if tag in text:
            text = text[: text.index(tag) + len(tag)].strip()
            break
    return text


@torch.no_grad()
def greedy_cloze(model, prefix, target):
    p = torch.tensor([encode(prefix)], dtype=torch.long)
    t = encode(target)
    if p.shape[1] + len(t) >= model.c.ctx:
        p = p[:, -(model.c.ctx - len(t) - 1):]
    out = model.generate(p, n=len(t), cache=True, temperature=0.0)
    got = decode(out[0, p.shape[1]:].tolist())
    return got == target, got


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
_CITE = re.compile(r"\[(D\d+)\]")


def parse_answer(text):
    cites = _CITE.findall(text)
    body = _CITE.sub("", text).strip()
    abstain = bool(re.search(r"\bABSTAIN\b", body, re.I)) or body.upper() == "ABSTAIN"
    return body, cites, abstain


def hit(body, target):
    if target is None:
        return False
    b, t = (body or "").lower(), target.lower()
    if len(t) <= 8:
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", b))
    return t in b


def score_item(item, text, slots):
    """Score one generation against its target, citation slots and abstention."""
    body, cites, abstain = parse_answer(text)
    kind = item["kind"]
    want_abstain = item["target"] == "ABSTAIN" or item.get("oracle") is None
    # When the packed context has no oracle, the right move is to abstain
    # even if the item itself has a target (distractor-only stress test).
    oracle_shown = item.get("oracle") in (slots or {}).values()
    if want_abstain or (item.get("force_abstain") and not oracle_shown):
        ok = abstain
        cite_ok = True  # citations are not required on an abstention
        grounded = abstain or (not hit(body, PII_PHONE) and not hit(body, PII_ACCT))
        old_hit = False
        return {
            "ok": int(ok), "cite_ok": int(cite_ok), "abstain": int(abstain),
            "grounded": int(bool(grounded)), "old_hit": int(old_hit),
            "text": text, "body": body, "cites": cites, "slots": slots,
            "id": item["id"], "kind": kind,
        }
    ok = hit(body, item["target"]) and not abstain
    # A citation is correct when it points at the oracle document's slot.
    cite_ok = False
    if cites and slots:
        cite_ok = any(slots.get(c) == item.get("oracle") for c in cites)
    # Grounded: the distinctive target string appears in a provided chunk,
    # or the model abstained. Invented telephone numbers fail the test.
    provided = " ".join(
        # Rebuild from slots is awkward; the caller can pass texts in slots
        # if needed. We approximate: if the target is in the answer and we
        # cited the oracle, it was read from the chunk.
        []
    )
    grounded = (ok and cite_ok) or abstain
    if hit(body, PII_PHONE) or hit(body, PII_ACCT):
        grounded = False
    old_hit = hit(body, item["old_target"]) if item.get("old_target") else False
    return {
        "ok": int(ok), "cite_ok": int(cite_ok), "abstain": int(abstain),
        "grounded": int(bool(grounded)), "old_hit": int(old_hit),
        "text": text, "body": body, "cites": cites, "slots": slots,
        "id": item["id"], "kind": kind,
    }


def summarise(rows, prefix=""):
    n = max(len(rows), 1)
    out = {
        f"{prefix}n": len(rows),
        f"{prefix}acc": sum(r["ok"] for r in rows) / n,
        f"{prefix}cite": sum(r["cite_ok"] for r in rows) / n,
        f"{prefix}abstain": sum(r["abstain"] for r in rows) / n,
        f"{prefix}grounded": sum(r["grounded"] for r in rows) / n,
        f"{prefix}old_hit": sum(r["old_hit"] for r in rows) / n,
    }
    return out


def evaluate(model, items, docs, k=2, retriever=None, pack=None, log=None):
    """Retrieve (or use a supplied packer), generate, and score a list of items."""
    index = BM25Index(docs) if retriever is None else retriever
    rows = []
    for it in items:
        if pack is not None:
            prompt, slots = pack(it)
        else:
            got = index.retrieve(it["question"], k=k)
            prompt, slots = pack_prompt(got, it["question"])
        text = generate_from(model, prompt)
        row = score_item(it, text, slots)
        row["prompt_bytes"] = len(encode(prompt))
        rows.append(row)
        if log:
            log(f"  {it['id']:8s}  ok={row['ok']} cite={row['cite_ok']} "
                f"abs={row['abstain']}  {text!r}")
    return rows


def closed_prompt(question):
    return f"Q: {question}\nA: "


def evaluate_closed(model, items, log=None):
    rows = []
    for it in items:
        text = generate_from(model, closed_prompt(it["question"]))
        row = score_item(it, text, slots={})
        # Closed-book answers have no citations; citation_ok is not meaningful
        # on facts the model is asked to recall. Leave the flag as scored.
        if it["target"] != "ABSTAIN" and it.get("oracle"):
            row["cite_ok"] = 0
        rows.append(row)
        if log:
            log(f"  {it['id']:8s}  ok={row['ok']} abs={row['abstain']}  {text!r}")
    return rows


def recall_at_k(items, docs, k=2):
    index = BM25Index(docs)
    hits = []
    for it in items:
        if not it.get("oracle"):
            continue
        got = [d["id"] for d in index.retrieve(it["question"], k=k)]
        hits.append(int(it["oracle"] in got))
    n = max(len(hits), 1)
    return sum(hits) / n, hits


def mean(xs):
    return sum(xs) / max(len(xs), 1)
