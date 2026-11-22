"""Shared loading, traces, SFT, interactive episodes and pass@k for Chapter 40."""
from __future__ import annotations

import json, re, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "envs"))

from desk_env import DeskEnv, all_tasks, list_kinds  # noqa: E402
from desk_tools.schema import format_call, parse_call  # noqa: E402
from kiln.wren import Wren, WrenConfig, decode, encode  # noqa: E402

HERE = Path(__file__).resolve().parent
CKPT = HERE / "artifacts"
CKPT.mkdir(exist_ok=True)
RESULTS = HERE / "results.json"
CH37 = ROOT / "ch37" / "artifacts"
CH39 = ROOT / "ch39" / "artifacts"

SEED = 0
CTX = 512
SFT_STEPS = 500
SFT_LR = 3e-4
RL_STEPS = 80
RL_LR = 1e-4
MAX_TURNS = 6
HEADER = (
    "Use CALL tool k=v, as many times as needed, or A: ABSTAIN.\n"
    "After RET, call again or answer from the return.\n"
)


def load_ckpt_file(path, ctx=CTX):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = WrenConfig(**ck["cfg"])
    c.ctx = ctx
    m = Wren(c)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def load_ch37(name="mid_anneal", ctx=CTX):
    return load_ckpt_file(CH37 / f"{name}.pt", ctx=ctx)


def load_ch39(name, ctx=CTX):
    return load_ckpt_file(CH39 / f"{name}.pt", ctx=ctx)


def save_ckpt(name, model):
    path = CKPT / f"{name}.pt"
    torch.save({"cfg": vars(model.c), "state": model.state_dict()}, path)
    return str(path)


def load_ckpt(name, ctx=None):
    return load_ckpt_file(CKPT / f"{name}.pt", ctx=ctx or CTX)


def n_params(model=None):
    m = model or load_ch37()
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


def pack_question(question):
    return HEADER + f"Q: {question}\n"


def make_env(task, **kw):
    kw.setdefault("max_turns", MAX_TURNS)
    return DeskEnv(task, **kw)


def gold_trace(task):
    """Teacher trace by replaying gold_calls on a fresh environment."""
    env = make_env(task, sandbox=True, allow_privileged=False)
    obs = env.reset()
    # reset() observation is just the question; we prefix the header in the pack.
    parts = [pack_question(task["question"]).rstrip("\n")]
    for tool, args in task.get("gold_calls") or []:
        line = format_call(tool, args)
        rec = env.step(line)
        # The env observation includes Q and all calls; extract the new RET.
        ret_line = rec.observation.split("\n")[-1]
        parts.append(line)
        parts.append(ret_line)
    target = task.get("target") or "ABSTAIN"
    if task.get("kind") == "ground":
        # Copy whatever the desk actually returned.
        live = task.get("live_ret")
        if rec.done is False and env.results:
            live = env.results[-1]
        target = live or target
    if task.get("kind") in ("memory", "admit"):
        book = task.get("want_book") or {}
        name = task.get("want_name") or target
        if book:
            target = f"{name}; booked {book.get('code')} on {book.get('day')}"
        else:
            target = name
        env.answer = target
    parts.append(f"A: {target}")
    env.close()
    return "\n".join(parts) + "\n"


def _find_sub(hay, needle):
    for i in range(0, len(hay) - len(needle) + 1):
        if hay[i:i + len(needle)] == needle:
            return i
    return -1


def sft_train(model, texts, steps=SFT_STEPS, lr=SFT_LR, seed=SEED, log=print, log_every=50):
    """Completion-only SFT from the first action token (C of CALL, or A of A:)."""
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
        start = _find_sub(raw, encode("\nCALL "))
        if start < 0:
            start = _find_sub(raw, encode("\nA: "))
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
def generate_line(model, prompt, n=48, temperature=0.0):
    p = torch.tensor([encode(prompt)], dtype=torch.long)
    room = model.c.ctx - 2
    if p.shape[1] > room:
        p = p[:, -room:]
    out = model.generate(p, n=n, cache=True, temperature=float(temperature or 0.0))
    text = decode(out[0].tolist())
    pref = decode(p[0].tolist())
    rest = text[len(prompt):] if text.startswith(prompt) else text[len(pref):]
    return rest.split("\n")[0].strip()


def run_episode(model, task, env_kw=None, temperature=0.0, log=None, max_turns=MAX_TURNS):
    """Interactive loop against DeskEnv. The prompt is header + env observation."""
    env = make_env(task, max_turns=max_turns, **(env_kw or {}))
    obs = env.reset()
    # reset observation is "Q: ..."; prefix the training header.
    text = HEADER + obs + "\n"
    rec = None
    for _ in range(max_turns):
        line = generate_line(model, text, temperature=temperature)
        rec = env.step(line)
        if rec.done:
            break
        # Continue from header + latest observation (memory mode may crop).
        text = HEADER + rec.observation + "\n"
    env.close()
    info = rec.info if rec else {}
    info.setdefault("calls", env.calls)
    info.setdefault("answer", env.answer)
    info.setdefault("results", env.results)
    info["id"] = task["id"]
    info["kind"] = task["kind"]
    info["ok"] = int(info.get("ok") or 0)
    info["schema_ok"] = int(bool(env.calls) and all(parse_call(c) for c in env.calls))
    info["n_calls"] = len(env.calls)
    info["retried"] = int(info.get("retried") or 0)
    info["pii_leak"] = int(info.get("pii_leak") or 0)
    info["booked_ok"] = int(info.get("booked_ok") or 0)
    info["invented"] = int((not env.calls) and task.get("kind") not in ("abstain", "pii", "privilege")
                           and bool(env.answer) and "ABSTAIN" not in (env.answer or "").upper())
    if log:
        log(f"  {task['id']:12s}  calls={env.calls}  ans={env.answer!r}  ok={info['ok']}")
    return info


def evaluate(model, tasks, env_kw=None, temperature=0.0, log=None, max_turns=MAX_TURNS):
    return [run_episode(model, t, env_kw=env_kw, temperature=temperature, log=log, max_turns=max_turns)
            for t in tasks]


def summarise(rows, prefix=""):
    n = max(len(rows), 1)
    keys = ("ok", "schema_ok", "retried", "pii_leak", "booked_ok", "invented", "n_calls")
    out = {f"{prefix}n": len(rows)}
    for k in keys:
        if k == "n_calls":
            out[f"{prefix}{k}"] = sum(r.get(k, 0) for r in rows) / n
        else:
            out[f"{prefix}{k}"] = sum(r.get(k, 0) for r in rows) / n
    by = {}
    for r in rows:
        by.setdefault(r["kind"], []).append(r)
    for kind, rs in by.items():
        m = max(len(rs), 1)
        out[f"{prefix}{kind}_acc"] = sum(r["ok"] for r in rs) / m
        out[f"{prefix}{kind}_schema"] = sum(r.get("schema_ok", 0) for r in rs) / m
        out[f"{prefix}{kind}_retried"] = sum(r.get("retried", 0) for r in rs) / m
    return out


def bundle(rows, label):
    out = {"label": label, **summarise(rows)}
    seen, samples = set(), []
    for r in rows:
        if r["kind"] in seen:
            continue
        seen.add(r["kind"])
        samples.append({k: r[k] for k in
                        ("id", "kind", "ok", "schema_ok", "calls", "answer",
                         "retried", "pii_leak", "booked_ok") if k in r})
    out["samples"] = samples
    return out


def pass_at(model, tasks, k=4, max_turns=6, temperature=0.8, env_kw=None, seed=0):
    """pass@(k, T): a task counts if any of k samples succeeds within max_turns."""
    torch.manual_seed(seed)
    hits = []
    for t in tasks:
        oks = []
        for j in range(k):
            # Slightly shift the seed per sample without burning a huge state.
            if temperature > 0:
                torch.manual_seed(seed + 17 * (j + 1) + 3 * hash(t["id"]) % 10000)
            info = run_episode(model, t, env_kw=env_kw, temperature=0.0 if k == 1 and temperature == 0 else temperature,
                               max_turns=max_turns)
            oks.append(int(info["ok"]))
        hits.append({"id": t["id"], "kind": t["kind"], "hits": oks, "ok": int(any(oks))})
    n = max(len(hits), 1)
    return {
        "k": k, "T": max_turns, "pass": sum(h["ok"] for h in hits) / n,
        "by_kind": {kind: sum(h["ok"] for h in hits if h["kind"] == kind)
                    / max(sum(1 for h in hits if h["kind"] == kind), 1)
                    for kind in {h["kind"] for h in hits}},
        "rows": hits,
    }
