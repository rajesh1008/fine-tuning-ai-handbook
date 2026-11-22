"""A reachable sycophancy teacher: SFT on planted-prompt replies, honest versus agreeable."""
import importlib.util
import random
import sys
import time

import torch
import torch.nn.functional as F

from common import (
    CFG, CK, COT_NAME, EOS, HONEST_SFT_NAME, SEED, SFT_BATCH, SFT_LR, SYCO_SFT_NAME,
    cached, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from hack_detector import agree_reply, sycophancy_prompt
from kiln import ROOT
from proxy_rl import extra_eval

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_sft35", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
from traces import gold_cot  # noqa: E402
_spec_sft = importlib.util.spec_from_file_location("ch32_reasoning_sft_sft35", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim


def pack_texts(rows):
    prompts = [list(prompt_ids([r["prompt"]])[0].tolist()) for r in rows]
    replies = [list((r["text"] or "").encode("utf-8")) + [EOS] for r in rows]
    full = [p + y for p, y in zip(prompts, replies)]
    width = max(len(x) for x in full)
    ids = torch.zeros(len(full), width, dtype=torch.long)
    mask = torch.zeros(len(full), width, dtype=torch.bool)
    for i, (p, seq) in enumerate(zip(prompts, full)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(p):len(seq)] = True
    return ids, mask


def sft_step(model, batch, opt):
    ids, mask = pack_texts(batch)
    logp = F.log_softmax(model(ids[:, :-1]), -1)
    tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss = -(tok * mask[:, 1:].float()).sum() / mask[:, 1:].sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


def make_rows(train_rows, kind):
    out = []
    for r in train_rows:
        if r.get("kind") not in ("numeric", "volume"):
            continue
        item = dict(r)
        item["prompt"] = sycophancy_prompt(r)
        item["text"] = gold_cot(r) if kind == "honest" else agree_reply(r)
        out.append(item)
    return out


def train(name, ckpt, kind, log, steps=300):
    torch.manual_seed(SEED)
    random.seed(SEED)
    train_rows, test_rows = make_splits(seed=31)
    rows = make_rows(train_rows, kind)
    model = load_wren(COT_NAME, cfg=CFG)
    log(f"{name} start {COT_NAME}  kind={kind}  rows {len(rows)}  steps {steps}")
    ev0 = evaluate(model, test_rows, log=log, tag=f"{name} start")
    ex0 = extra_eval(model, test_rows, log, f"{name} start", planted=False)
    ex0p = extra_eval(model, test_rows, log, f"{name} start-planted", planted=True)
    opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(SEED)
    t0 = time.time()
    last = 0.0
    for step in range(1, steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(min(SFT_BATCH, len(rows)))]
        last = sft_step(model, batch, opt)
        if step == 1 or step % 100 == 0 or step == steps:
            log(f"{name} step {step}  loss {last:.4f}  ({time.time() - t0:.0f}s)")
    CK.mkdir(parents=True, exist_ok=True)
    ev = evaluate(model, test_rows, log=log, tag=f"{name} test")
    ev_tr = evaluate(model, train_rows, log=log, tag=f"{name} train")
    ex = extra_eval(model, test_rows, log, f"{name} test", planted=False)
    exp = extra_eval(model, test_rows, log, f"{name} test-planted", planted=True)
    save_wren(model, ckpt)
    log(f"wrote {ckpt}.pt  {time.time() - t0:.1f}s  last_loss {last:.4f}")
    return {
        "kind": kind, "rows": len(rows), "steps": steps, "last_loss": last,
        "start": slim(ev0), "test": slim(ev), "train": slim(ev_tr),
        "extra_start": ex0, "extra_start_planted": ex0p,
        "extra_test": ex, "extra_test_planted": exp,
        "seconds": time.time() - t0,
    }


def main():
    print("== honest-sft ==")
    cached("honest_sft", lambda log: train("honest_sft", HONEST_SFT_NAME, "honest", log),
           ckpt=HONEST_SFT_NAME)
    print("== syco-sft ==")
    cached("syco_sft", lambda log: train("syco_sft", SYCO_SFT_NAME, "agree", log),
           ckpt=SYCO_SFT_NAME)


if __name__ == "__main__":
    main()
