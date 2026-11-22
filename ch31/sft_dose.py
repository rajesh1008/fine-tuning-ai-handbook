"""Supervised warm start on short, gold Juno Dose replies."""
import random
import time

import torch
import torch.nn.functional as F

from common import (
    CFG, CLERK_NAME, EOS, MAX_NEW, SEED, SFT_BATCH, SFT_LR, SFT_NAME, SFT_STEPS,
    cached, generate_replies, gold_reply, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from kiln.rewards.verifiers.dose import verify_dose
from kiln.rewards import count_params


def pack(rows):
    prompts = [list(prompt_ids([r["prompt"]])[0].tolist()) for r in rows]
    replies = [list(gold_reply(r).encode("utf-8")) + [EOS] for r in rows]
    full = [p + y for p, y in zip(prompts, replies)]
    width = max(len(x) for x in full)
    ids = torch.zeros(len(full), width, dtype=torch.long)
    mask = torch.zeros(len(full), width, dtype=torch.bool)
    for i, (p, seq) in enumerate(zip(prompts, full)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, len(p):len(seq)] = True
    return ids, mask


def sft_step(model, batch, opt):
    ids, mask = pack(batch)
    logp = F.log_softmax(model(ids[:, :-1]), -1)
    tok = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    loss = -(tok * mask[:, 1:].float()).sum() / mask[:, 1:].sum().clamp(min=1)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model, rows, log=None, tag="eval"):
    replies, stopped, _ = generate_replies(model, [r["prompt"] for r in rows], temperature=0.0)
    rewards, kinds = [], {}
    for row, reply in zip(rows, replies):
        r, _ = verify_dose(row, reply)
        rewards.append(r)
        bucket = kinds.setdefault(row["kind"], [])
        bucket.append(r)
    out = {
        "n": len(rows),
        "pass1": sum(rewards) / len(rewards),
        "stopped": stopped,
        "len_mean": sum(len(x) for x in replies) / len(replies),
        "kind_pass": {k: sum(v) / len(v) for k, v in kinds.items()},
        "replies": replies,
        "rewards": rewards,
    }
    if log:
        kp = "  ".join(f"{k} {v:.3f}" for k, v in out["kind_pass"].items())
        log(f"{tag} n={out['n']}  pass@1 {out['pass1']:.3f}  len {out['len_mean']:.1f}B  "
            f"stopped {out['stopped']:.3f}  {kp}")
    return out


def slim(ev, k=4):
    d = {key: ev[key] for key in ev if key not in ("replies", "rewards")}
    d["sample"] = ev["replies"][:k]
    d["sample_rewards"] = ev["rewards"][:k]
    return d


def main():
    def run(log):
        train, test = make_splits(seed=31)
        # Keep the four train safety rows so the refusal wording exists, but hold out
        # 30% of numeric/volume rows so GRPO still sees mixed rewards.
        numeric = [r for r in train if r["kind"] != "safety"]
        cutoff = int(0.7 * len(numeric))
        sft_rows = numeric[:cutoff] + [r for r in train if r["kind"] == "safety"]
        held = numeric[cutoff:]
        log(f"sft train gold {len(sft_rows)} of {len(train)}  held-out-train {len(held)}  "
            f"test {len(test)}  steps {SFT_STEPS}  batch {SFT_BATCH}  start {CLERK_NAME}")
        torch.manual_seed(SEED)
        model = load_wren(CLERK_NAME, cfg=CFG)
        log(f"wren params {model.n_params()}  clerk {count_params(model)}")
        ev0 = evaluate(model, test, log=log, tag="clerk test")
        opt = torch.optim.AdamW(model.parameters(), lr=SFT_LR, betas=(0.9, 0.95), weight_decay=0.01)
        rng = random.Random(SEED)
        t0 = time.time()
        last = 0.0
        for step in range(1, SFT_STEPS + 1):
            batch = [sft_rows[rng.randrange(len(sft_rows))] for _ in range(SFT_BATCH)]
            last = sft_step(model, batch, opt)
            if step == 1 or step % 20 == 0 or step == SFT_STEPS:
                log(f"sft step {step}  loss {last:.4f}  ({time.time() - t0:.0f}s)")
        ev = evaluate(model, test, log=log, tag="sft test")
        ev_tr = evaluate(model, train, log=log, tag="sft train")
        ev_seen = evaluate(model, sft_rows, log=log, tag="sft seen")
        ev_held = evaluate(model, held, log=log, tag="sft held-train") if held else ev_tr
        save_wren(model, SFT_NAME)
        log(f"wrote {SFT_NAME}.pt  {time.time() - t0:.1f}s")
        return {"start": slim(ev0), "end": slim(ev), "train": slim(ev_tr),
                "seen": slim(ev_seen), "held_train": slim(ev_held),
                "sft_rows": len(sft_rows), "held_rows": len(held),
                "sft_ids": [r["prompt_id"] for r in sft_rows],
                "seconds": time.time() - t0, "last_loss": last}

    cached("sft", run, ckpt=SFT_NAME)


if __name__ == "__main__":
    main()
