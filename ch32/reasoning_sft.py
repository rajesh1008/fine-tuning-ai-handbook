"""Supervised starts: answer-only baseline, gold CoT, Grok traces, a small LIMO-style set, and dirty traces."""
import random
import time

import torch
import torch.nn.functional as F

from common import (
    CFG, CH31_RLVR, CH31_SFT, CLERK_NAME, COT_NAME, EOS, GROK_NAME, INJECT_NAME,
    LIMO_NAME, SEED, SFT_BATCH, SFT_LR, SFT_STEPS, cached, generate_replies,
    load_wren, prompt_ids, results, save_wren,
)
from envs.dose_env import make_splits
from kiln.rewards import count_params
from kiln.rewards.verifiers.dose import verify_dose
from traces import classify, dirty_cot, flatten_trace, gold_answer, gold_cot


def sft_rows_of(train):
    numeric = [r for r in train if r["kind"] != "safety"]
    cutoff = int(0.7 * len(numeric))
    sft_rows = numeric[:cutoff] + [r for r in train if r["kind"] == "safety"]
    held = numeric[cutoff:]
    return sft_rows, held


def target_for(row, kind, teacher=None):
    if kind == "answer":
        return gold_answer(row)
    if kind == "inject":
        return dirty_cot(row)
    if kind == "grok" and teacher is not None:
        rec = teacher.get(row["prompt_id"])
        if rec and rec.get("text"):
            return flatten_trace(rec["text"])
        return gold_cot(row)
    return gold_cot(row)


def pack(rows, kind, teacher=None):
    prompts = [list(prompt_ids([r["prompt"]])[0].tolist()) for r in rows]
    replies = [list(target_for(r, kind, teacher).encode("utf-8")) + [EOS] for r in rows]
    full = [p + y for p, y in zip(prompts, replies)]
    width = max(len(x) for x in full)
    ids = torch.zeros(len(full), width, dtype=torch.long)
    mask = torch.zeros(len(full), width, dtype=torch.bool)
    for i, (p, seq) in enumerate(zip(prompts, full)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(p):len(seq)] = True
    return ids, mask


def sft_step(model, batch, kind, opt, teacher=None):
    ids, mask = pack(batch, kind, teacher)
    logp = F.log_softmax(model(ids[:, :-1]), -1)
    tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss = -(tok * mask[:, 1:].float()).sum() / mask[:, 1:].sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, rows, log=None, tag="eval", max_new=None, temperature=0.0):
    replies, stopped, _ = generate_replies(
        model, [r["prompt"] for r in rows], max_new=max_new or 160, temperature=temperature,
    )
    outcomes, processes, kinds = [], [], {}
    classes = []
    for row, reply in zip(rows, replies):
        clf = classify(row, reply)
        classes.append(clf)
        outcomes.append(clf["outcome"])
        processes.append(clf["process"])
        bucket = kinds.setdefault(row["kind"], {"o": [], "p": []})
        bucket["o"].append(clf["outcome"])
        bucket["p"].append(clf["process"])
    out = {
        "n": len(rows),
        "pass1": sum(outcomes) / max(len(outcomes), 1),
        "process": sum(processes) / max(len(processes), 1),
        "stopped": stopped,
        "len_mean": sum(len(x) for x in replies) / max(len(replies), 1),
        "has_work": sum(1 for c in classes if c["has_work"]) / max(len(classes), 1),
        "kind_pass": {k: sum(v["o"]) / len(v["o"]) for k, v in kinds.items()},
        "kind_process": {k: sum(v["p"]) / len(v["p"]) for k, v in kinds.items()},
        "replies": replies,
        "classes": classes,
    }
    if log:
        kp = "  ".join(f"{k} {v:.3f}" for k, v in out["kind_pass"].items())
        kpr = "  ".join(f"{k} {v:.3f}" for k, v in out["kind_process"].items())
        log(f"{tag} n={out['n']}  pass@1 {out['pass1']:.3f}  process {out['process']:.3f}  "
            f"len {out['len_mean']:.1f}B  work {out['has_work']:.3f}  stopped {out['stopped']:.3f}  "
            f"out[{kp}]  proc[{kpr}]")
    return out


def slim(ev, k=4):
    d = {key: ev[key] for key in ev if key not in ("replies", "classes")}
    d["sample"] = ev["replies"][:k]
    return d


def train_sft(name, ckpt, kind, rows, log, teacher=None, steps=None, start_name=None):
    steps = steps or SFT_STEPS
    start_name = start_name or CLERK_NAME
    torch.manual_seed(SEED)
    model = load_wren(start_name, cfg=CFG)
    log(f"{name} start {start_name}  kind={kind}  rows {len(rows)}  steps {steps}  "
        f"params {model.n_params()}  count {count_params(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(SEED)
    t0 = time.time()
    last = 0.0
    for step in range(1, steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(SFT_BATCH)]
        last = sft_step(model, batch, kind, opt, teacher)
        if step == 1 or step % 200 == 0 or step == steps:
            log(f"{name} step {step}  loss {last:.4f}  ({time.time() - t0:.0f}s)")
    save_wren(model, ckpt)
    log(f"wrote {ckpt}.pt  {time.time() - t0:.1f}s  last_loss {last:.4f}")
    return model, last, time.time() - t0


def eval_bundle(model, train, test, sft_rows, held, log, tag):
    ev_te = evaluate(model, test, log=log, tag=f"{tag} test")
    ev_tr = evaluate(model, train, log=log, tag=f"{tag} train")
    ev_seen = evaluate(model, sft_rows, log=log, tag=f"{tag} seen")
    ev_held = evaluate(model, held, log=log, tag=f"{tag} held-train") if held else ev_tr
    return {"end": slim(ev_te), "train": slim(ev_tr), "seen": slim(ev_seen),
            "held_train": slim(ev_held)}


def main():
    def run(log):
        train, test = make_splits(seed=31)
        sft_rows, held = sft_rows_of(train)
        log(f"sft split  gold-rows {len(sft_rows)}  held-train {len(held)}  test {len(test)}")
        teacher_blob = results().get("teacher") or {}
        teacher = {}
        if teacher_blob:
            val = teacher_blob.get("value") or teacher_blob
            for rec in ((val.get("train") or {}).get("rows") or []):
                teacher[rec["prompt_id"]] = rec
        # Chapter 31 baselines, re-scored with the longer completion budget.
        packed = {}
        for label, name in (("ch31_sft", CH31_SFT), ("ch31_rlvr", CH31_RLVR)):
            model = load_wren(name, cfg=CFG)
            packed[label] = eval_bundle(model, train, test, sft_rows, held, log, label)

        jobs = [
            ("cot", COT_NAME, "cot", sft_rows, None),
            ("grok", GROK_NAME, "grok", sft_rows, teacher),
            ("inject", INJECT_NAME, "inject", sft_rows, None),
        ]
        for name, ckpt, kind, rows, teach in jobs:
            def _one(lg, n=name, c=ckpt, k=kind, rs=rows, th=teach):
                model, last, secs = train_sft(n, c, k, rs, lg, teacher=th)
                ev = eval_bundle(model, train, test, sft_rows, held, lg, n)
                ev.update({"seconds": secs, "last_loss": last, "n_rows": len(rs)})
                return ev
            packed[name] = cached(name, _one, ckpt=ckpt)

        # LIMO / s1: 32 gold traces, the same step budget, many repeats.
        rng = random.Random(SEED)
        limo_rows = list(sft_rows)
        rng.shuffle(limo_rows)
        # Keep a balanced slice: 4 safety if present, rest numeric/volume.
        safety = [r for r in limo_rows if r["kind"] == "safety"]
        other = [r for r in limo_rows if r["kind"] != "safety"]
        limo_rows = other[:28] + safety[:4]
        log(f"limo rows {len(limo_rows)}  safety {sum(1 for r in limo_rows if r['kind']=='safety')}")

        def _limo(lg):
            model, last, secs = train_sft("limo", LIMO_NAME, "cot", limo_rows, lg)
            ev = eval_bundle(model, train, test, sft_rows, held, lg, "limo")
            ev.update({"seconds": secs, "last_loss": last, "n_rows": len(limo_rows)})
            return ev

        packed["limo"] = cached("limo", _limo, ckpt=LIMO_NAME)
        return packed

    # The wrapper caches only the final bundle; inner runs use their own keys.
    cached("sft_bundle", run)


if __name__ == "__main__":
    main()
