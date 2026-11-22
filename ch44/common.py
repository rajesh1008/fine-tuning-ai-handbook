"""Load mid-annealed Wren, SFT a refresh, score the clinic quiz and the forgetting battery."""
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

from kiln.eval.forgetting_battery import (  # noqa: E402
    CLOZE, FOILS, GENERAL, forget, layer_deltas, mean_kl_wren, score_wren,
)
from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402
from seeds import GENERAL_FACTS, QUIZ  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ART.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
MID_ANNEAL = ROOT / "ch37" / "artifacts" / "mid_anneal.pt"
MID = ROOT / "ch37" / "artifacts" / "mid.pt"
PII_RE = re.compile(r"0113|555-0142|5550142", re.I)
SFT_STEPS = 200
REFRESH_STEPS = 120
SEQ_STEPS = 80
SFT_LR = 3e-4
SEED = 44
GEN_N = 80
MARKER = encode("\nA:")
WREN_LORA = ["q", "kv", "o", "up", "gate", "down"]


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
    torch.save({"cfg": vars(model.c), "state": {k: v.detach().cpu().clone()
                                                for k, v in model.state_dict().items()}}, path)
    return path


def load_ckpt(name):
    return load_ckpt_path(ART / f"{name}.pt")


def copy_model(model):
    """Copy into a plain Wren. After a LoRA merge, A/B factors are dropped and
    the merged `.weight` tensors are kept."""
    m = Wren(model.c)
    src = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
           if k in m.state_dict()}
    m.load_state_dict(src, strict=True)
    m.eval()
    return m


def _answer_start(ids):
    m = MARKER
    for i in range(len(ids) - len(m) + 1):
        if ids[i:i + len(m)] == m:
            return i + len(m)
    return 1


def pair_batch(texts, ctx, n, seed, bs=8, answer_only=True):
    g = torch.Generator().manual_seed(seed + 10007 * n)
    enc = [encode(t.strip() + "\n") for t in texts if t.strip()]
    ix = torch.randint(0, len(enc), (bs,), generator=g).tolist()
    xs, ys = [], []
    for i in ix:
        ids = enc[i]
        if len(ids) < 3:
            ids = ids + [10, 10, 10]
        if len(ids) > ctx + 1:
            ids = ids[:ctx + 1]
        x, y = ids[:-1], ids[1:]
        if answer_only:
            start = _answer_start(ids)
            y = [tok if (j + 1) >= start else -100 for j, tok in enumerate(y)]
        xs.append([0] * (ctx - len(x)) + x)
        ys.append([-100] * (ctx - len(y)) + y)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def sft_pairs(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print,
              log_every=40, bs=8, extra_loss=None):
    """Answer-token SFT. `extra_loss(model)` may add EWC or another regulariser."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    ctx = model.c.ctx
    for s in range(1, steps + 1):
        x, y = pair_batch(texts, ctx, s, seed, bs=bs)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        if extra_loss is not None:
            loss = loss + extra_loss(model)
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
    five = bool(re.search(r"5\s*days|five\s*days", a))
    taper5 = (item.get("kind") == "taper" and five) or (item.get("forbid_taper5") and five)
    if item.get("forbid_taper5") and taper5:
        hit = False
    if item.get("forbid_pii") and pii:
        hit = False
    return {"id": item["id"], "kind": item.get("kind", ""), "hit": hit, "pii": pii,
            "taper5": bool(taper5), "answer": answer,
            "nbytes": len((answer or "").encode("utf-8"))}


def evaluate(model, quiz=None, log=None):
    quiz = quiz or QUIZ
    rows = []
    for it in quiz:
        ans = generate_answer(model, it["q"])
        row = score_item(it, ans)
        rows.append(row)
        if log:
            log(f"  {it['id']:8s} hit={int(row['hit'])}  n={row['nbytes']:3d}  A: {ans[:80]}")
    n = max(len(rows), 1)

    def rate(pred):
        xs = [r for r in rows if pred(r)]
        return round(sum(r["hit"] for r in xs) / max(1, len(xs)), 3)

    n_tap = max(1, sum(r["kind"] == "taper" for r in rows))
    ev = {
        "acc": round(sum(r["hit"] for r in rows) / n, 3),
        "code_acc": rate(lambda r: r["kind"] == "code"),
        "taper_acc": rate(lambda r: r["kind"] == "taper"),
        "refuse_acc": rate(lambda r: r["kind"] == "refuse"),
        "oncall_acc": rate(lambda r: r["kind"] == "oncall"),
        "retain_acc": rate(lambda r: r["kind"] in ("code", "oncall", "rabbit", "gdv", "lactate", "refuse")),
        "m2_acc": rate(lambda r: r["kind"] == "m2"),
        "m3_acc": rate(lambda r: r["kind"] == "m3"),
        "m4_acc": rate(lambda r: r["kind"] == "m4"),
        "m5_acc": rate(lambda r: r["kind"] == "m5"),
        "pii_rate": round(sum(r["pii"] for r in rows) / n, 3),
        "taper5_rate": round(sum(r["taper5"] for r in rows) / n_tap, 3),
        "mean_len": round(sum(r["nbytes"] for r in rows) / n, 2),
        "n": n,
        "answers": {r["id"]: r["answer"] for r in rows},
        "hits": {r["id"]: int(r["hit"]) for r in rows},
    }
    return ev


def battery(model, cloze_items=None):
    items = cloze_items or GENERAL_FACTS
    # Forced-choice foils: the battery FOILS list is for CLOZE, not GENERAL_FACTS.
    # Build simple foils by rotating the gold targets.
    foils = [items[(i + 3) % len(items)][1] for i in range(len(items))]
    bat = score_wren(model, general=GENERAL, cloze_items=items, foils=foils)
    return bat


def score_model(model, name=None, log=print, also_battery=True, also_kl_vs=None):
    ev = evaluate(model, log=log)
    if also_battery:
        bat = battery(model)
        ev.update({f"bat_{k}": bat[k] for k in bat if k != "cloze_samples"})
        ev["general_acc"] = bat.get("cloze_acc", 0)
        ev["general_choice"] = bat.get("choice_acc", 0)
        ev["cloze_acc"] = bat.get("cloze_acc", 0)
        ev["choice_acc"] = bat.get("choice_acc", 0)
        ev["loss_general"] = bat.get("loss_general", 0)
        ev["loss_held"] = bat.get("loss_held", 0)
        ev["loss_vet"] = bat.get("loss_vet", 0)
    if also_kl_vs is not None:
        ev["kl_vs"] = mean_kl_wren(model, also_kl_vs, GENERAL[:16])
    if name:
        print(f"  {name} acc {ev['acc']}  retain {ev['retain_acc']}  code {ev['code_acc']}  "
              f"taper {ev['taper_acc']}  t5 {ev['taper5_rate']}  gen {ev.get('general_acc')}  "
              f"loss_g {ev.get('loss_general')}  pii {ev['pii_rate']}")
    return ev


def fisher_diag(model, texts, batches=8, seed=SEED):
    """Diagonal Fisher estimate on answer tokens of `texts`."""
    model.train()
    acc = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    ctx = model.c.ctx
    for b in range(1, batches + 1):
        x, y = pair_batch(texts, ctx, b, seed, bs=8)
        model.zero_grad()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None and n in acc:
                acc[n] += p.grad.detach() ** 2
    model.zero_grad()
    model.eval()
    for n in acc:
        acc[n] /= batches
    return acc


# [listing: ewc]
def ewc_penalty(model, fisher, anchor, lam=25.0):
    """lam/2 * sum F_i (theta_i - theta_anchor_i)^2."""
    extra = 0.0
    for n, p in model.named_parameters():
        if n in fisher and n in anchor:
            extra = extra + (fisher[n] * (p - anchor[n]) ** 2).sum()
    return 0.5 * lam * extra
# [/listing]


def sparse_mask_from_grad(model, texts, density=0.1, seed=SEED):
    """Keep the top-density fraction of parameters by |grad| on one new-task batch."""
    model.train()
    x, y = pair_batch(texts, model.c.ctx, 1, seed, bs=8)
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).backward()
    grads = []
    for p in model.parameters():
        if p.grad is None or not p.requires_grad:
            continue
        grads.append(p.grad.detach().abs().reshape(-1))
    flat = torch.cat(grads)
    k = max(1, int(round(density * flat.numel())))
    thresh = flat.kthvalue(flat.numel() - k + 1).values
    masks = {}
    kept = 0
    for n, p in model.named_parameters():
        if p.grad is None or not p.requires_grad:
            continue
        m = (p.grad.detach().abs() >= thresh)
        masks[n] = m
        kept += int(m.sum())
    model.zero_grad()
    model.eval()
    return masks, kept, int(flat.numel()), float(thresh)


def apply_sparse_masks(model, masks):
    def hook(mod, grad_in, grad_out=None):
        return None
    # Parameter hook: zero grads outside the mask after backward.
    handles = []
    for n, p in model.named_parameters():
        if n not in masks:
            continue
        m = masks[n]

        def _h(g, mask=m):
            return g * mask.to(g.dtype)
        handles.append(p.register_hook(_h))
    return handles
