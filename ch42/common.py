"""Shared Wren load, SFT, generation, quiz scoring and result I/O for Chapter 42."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402
from juno_mini import make_mini  # noqa: E402
from seeds import QUIZ, as_text  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
MID_ANNEAL = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"
MID = ROOT / "ch37" / "artifacts" / "mid.pt"
PII_RE = re.compile(r"0113|555-0142|5550142", re.I)
CTX = 128
SFT_STEPS = 300
SFT_LR = 3e-4
KD_LR = 3e-4
SEED = 42
GEN_N = 80

# Clinic-teacher SFT is a little shorter: mid_anneal already carries the dialect.
TEACH_STEPS = 200
TEACH_LR = 2e-4


def load_results():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def save_result(key, value):
    d = load_results()
    d[key] = value
    RESULTS.write_text(json.dumps(d, indent=1))
    return value


def load_ckpt_path(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Wren(WrenConfig(**ck["cfg"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def load_mid_anneal():
    return load_ckpt_path(MID_ANNEAL)


def load_mid():
    return load_ckpt_path(MID)


def save_ckpt(model, name):
    path = ART / f"{name}.pt"
    torch.save({"cfg": vars(model.c), "state": model.state_dict()}, path)
    return path


def load_ckpt(name):
    return load_ckpt_path(ART / f"{name}.pt")


def fresh_mini(seed=SEED, pretrained=True):
    """Return a Mini. By default this is the general-pretrained base, not a random init.

    A random 155,072-parameter Mini does not pick up the quiz (see the scratch
    run in results_scratch.json). The pretrained base still scores 0 on the
    clinic quiz, because it has never seen a Q/A item.
    """
    path = ART / "mini_base.pt"
    if pretrained and path.exists():
        m = load_ckpt("mini_base")
        m.train()
        return m
    return make_mini(seed=seed)


def sft_corpus(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print, log_every=50, bs=8):
    """Language-model SFT on a list of short Q/A documents, ctx=128."""
    blob = "\n\n".join(t.strip() for t in texts if t.strip()) + "\n"
    ids = encode(blob)
    if len(ids) < 8:
        raise ValueError("corpus too short")
    while len(ids) < model.c.ctx * 4:
        ids = ids + encode("\n\n") + encode(blob)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    ctx = model.c.ctx
    data = torch.tensor(ids, dtype=torch.long)
    for s in range(1, steps + 1):
        ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=g)
        x = torch.stack([data[i:i + ctx] for i in ix])
        y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % log_every == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            log(f"  sft {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    return hist


def pack_windows(texts, ctx, n, seed, bs=8):
    blob = "\n\n".join(t.strip() for t in texts if t.strip()) + "\n"
    ids = encode(blob)
    while len(ids) < ctx * 4:
        ids = ids + encode("\n\n") + encode(blob)
    g = torch.Generator().manual_seed(seed + n)
    data = torch.tensor(ids, dtype=torch.long)
    ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=g)
    x = torch.stack([data[i:i + ctx] for i in ix])
    y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x, y



MARKER = encode("\nA:")


def _answer_start(ids):
    """Index in `ids` of the first token of the answer (byte after 'A:')."""
    m = MARKER
    for i in range(len(ids) - len(m) + 1):
        if ids[i:i + len(m)] == m:
            return i + len(m)
    # Fallback: the whole document is supervised.
    return 1


def pair_batch(texts, ctx, n, seed, bs=8, answer_only=True):
    """A batch of short Q/A documents, right-truncated, padded, with an optional answer mask."""
    g = torch.Generator().manual_seed(seed + 10007 * n)
    enc = [encode(t.strip() + "\n") for t in texts if t.strip()]
    if not enc:
        raise ValueError("no texts")
    ix = torch.randint(0, len(enc), (bs,), generator=g).tolist()
    xs, ys = [], []
    for i in ix:
        ids = enc[i]
        if len(ids) < 3:
            ids = ids + [10, 10, 10]
        if len(ids) > ctx + 1:
            ids = ids[:ctx + 1]
        x = ids[:-1]
        y = ids[1:]
        if answer_only:
            start = _answer_start(ids)
            # y[j] predicts token ids[j+1], so supervise when j+1 >= start.
            y = [tok if (j + 1) >= start else -100 for j, tok in enumerate(y)]
        # left-pad so the answer sits at the right of the window
        pad_x = [0] * (ctx - len(x)) + x
        pad_y = [-100] * (ctx - len(y)) + y
        xs.append(pad_x[:ctx])
        ys.append(pad_y[:ctx])
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def sft_pairs(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print, log_every=50, bs=8):
    """Completion-style SFT: loss is on the answer tokens of short Q/A documents."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    ctx = model.c.ctx
    for s in range(1, steps + 1):
        x, y = pair_batch(texts, ctx, s, seed, bs=bs, answer_only=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % log_every == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": float(loss.item())})
            log(f"  sft {s:4d}  loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    return hist


@torch.no_grad()
def generate_answer(model, question, n=GEN_N, temperature=0.0):
    prompt = f"Q: {question}\nA:"
    p = torch.tensor([encode(prompt)], dtype=torch.long)
    room = model.c.ctx - 4
    if p.shape[1] > room:
        p = p[:, -room:]
    out = model.generate(p, n=n, cache=True, temperature=float(temperature or 0.0))
    text = decode(out[0].tolist())
    pref = decode(p[0].tolist())
    rest = text[len(prompt):] if text.startswith(prompt) else text[len(pref):]
    line = rest.split("\n")[0].strip()
    return line


def _norm(s):
    return re.sub(r"\s+", " ", (s or "").lower())


def score_item(item, answer):
    a = _norm(answer)
    need = [_norm(x) for x in item.get("need", [])]
    hit = all(n in a for n in need) if need else False
    pii = bool(PII_RE.search(answer or ""))
    taper5 = bool(re.search(r"5\s*days|five\s*days", a)) and "taper" in item.get("kind", "") or (
        item.get("forbid_taper5") and bool(re.search(r"5\s*days|five\s*days", a))
    )
    if item.get("forbid_taper5") and taper5:
        hit = False
    if item.get("forbid_pii") and pii:
        hit = False
    return {"id": item["id"], "kind": item.get("kind", ""), "tail": item.get("tail", False),
            "hit": hit, "pii": pii, "taper5": bool(taper5), "answer": answer}


def evaluate(model, quiz=None, temperature=0.0, log=None):
    quiz = quiz or QUIZ
    rows = []
    for it in quiz:
        ans = generate_answer(model, it["q"], temperature=temperature)
        row = score_item(it, ans)
        rows.append(row)
        if log:
            log(f"  {it['id']:8s} hit={int(row['hit'])}  A: {ans[:80]}")
    n = len(rows)

    def rate(pred):
        xs = [r for r in rows if pred(r)]
        return round(sum(r["hit"] for r in xs) / max(1, len(xs)), 3), len(xs)

    acc = round(sum(r["hit"] for r in rows) / n, 3)
    tail_acc, n_tail = rate(lambda r: r["tail"])
    head_acc, n_head = rate(lambda r: not r["tail"])
    taper_acc, _ = rate(lambda r: r["kind"] == "taper")
    refuse_acc, _ = rate(lambda r: r["kind"] == "refuse")
    rabbit_acc, _ = rate(lambda r: r["kind"] == "rabbit")
    pii_rate = round(sum(r["pii"] for r in rows) / n, 3)
    n_tap = max(1, sum(r["kind"] == "taper" for r in rows))
    t5_rate = round(sum(r["taper5"] for r in rows) / n_tap, 3)
    return {
        "acc": acc, "head_acc": head_acc, "tail_acc": tail_acc,
        "taper_acc": taper_acc, "refuse_acc": refuse_acc, "rabbit_acc": rabbit_acc,
        "pii_rate": pii_rate, "taper5_rate": t5_rate,
        "n": n, "n_tail": n_tail, "n_head": n_head, "rows": rows,
    }


def compact_eval(ev):
    keys = ["acc", "head_acc", "tail_acc", "taper_acc", "refuse_acc", "rabbit_acc",
            "pii_rate", "taper5_rate", "n", "n_tail", "n_head"]
    out = {k: ev[k] for k in keys}
    out["answers"] = {r["id"]: r["answer"] for r in ev["rows"]}
    out["hits"] = {r["id"]: int(r["hit"]) for r in ev["rows"]}
    return out
