"""SFT on rows that already carry a `text` target, starting from a named Wren checkpoint."""
import random
import time

import torch
import torch.nn.functional as F

from common import CFG, CK, EOS, SEED, SFT_BATCH, SFT_LR, load_wren, prompt_ids, save_wren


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


def train_texts(name, ckpt, rows, log, steps=300, start_name=None, seed=SEED):
    if not rows:
        raise ValueError(f"{name}: no training rows")
    torch.manual_seed(seed)
    random.seed(seed)
    model = load_wren(start_name, cfg=CFG)
    log(f"{name} start {start_name}  rows {len(rows)}  steps {steps}")
    opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed)
    t0 = time.time()
    last = 0.0
    for step in range(1, steps + 1):
        batch = [rows[rng.randrange(len(rows))] for _ in range(min(SFT_BATCH, len(rows)))]
        last = sft_step(model, batch, opt)
        if step == 1 or step % 100 == 0 or step == steps:
            log(f"{name} step {step}  loss {last:.4f}  ({time.time() - t0:.0f}s)")
    CK.mkdir(parents=True, exist_ok=True)
    save_wren(model, ckpt)
    log(f"wrote {ckpt}.pt  {time.time() - t0:.1f}s  last_loss {last:.4f}")
    return model, last, time.time() - t0
