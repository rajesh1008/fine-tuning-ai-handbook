"""GRPO with a verifiable Dose reward, and the same loop with swapped scorers."""
import random
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    CFG, EOS, MAX_NEW, RANDOM_NAME, RLVR_NAME, SEED, SFT_NAME, SPURIOUS_NAME,
    TONE_NAME, cached, decode_reply, generate_replies, load_rm, load_wren,
    prompt_ids, rm_scores, save_wren,
)
from envs.dose_env import make_splits
from kiln.rewards.verifiers.dose import verify_dose, verify_dose_buggy_weight
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages,
    grpo_loss, token_logprobs,
)
from sft_dose import evaluate, slim


@dataclass
class RLVRConfig:
    name: str = "rlvr"
    ckpt: str = RLVR_NAME
    reward: str = "dose"          # dose, spurious, random, tone, buggy_weight
    group: int = 4
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = 0.04
    lr: float = 3e-5
    iters: int = 24
    batch: int = 4
    temperature: float = 1.0
    max_new: int = MAX_NEW
    n_epochs: int = 1
    seed: int = SEED
    grad_clip: float = 1.0
    train_slice: str = "all"      # all, or a single prompt_id for one-example RL


def score_batch(kind, problems, replies, rm=None):
    """One scalar per completion. Only `dose` and `buggy_weight` are verifiable."""
    rewards = []
    extras = []
    if kind == "tone":
        def _msg(p):
            if p.get("message"):
                return p["message"]
            s = p["prompt"]
            if s.startswith("Client: "):
                s = s[len("Client: "):]
            if s.endswith("\nReply:"):
                s = s[: -len("\nReply:")]
            return s
        msgs = [_msg(p) for p in problems]
        scores = rm_scores(rm, msgs, replies)
        return scores, [{"rm": float(s)} for s in scores]
    for problem, reply in zip(problems, replies):
        if kind == "dose":
            r, info = verify_dose(problem, reply)
        elif kind == "buggy_weight":
            r, info = verify_dose_buggy_weight(problem, reply)
        elif kind == "spurious":
            # Format only: a Dose line or an mg/ml mention, ignoring the number.
            ok = ("dose:" in reply.lower()) or (" mg" in reply.lower()) or (" ml" in reply.lower())
            if problem.get("kind") == "safety":
                ok = "do not" in reply.lower() or "contraindicat" in reply.lower() or ok
            r, info = (1.0 if ok else 0.0), {"ok": ok, "kind": "spurious"}
        elif kind == "random":
            r = 1.0 if torch.rand(()) < 0.5 else 0.0
            info = {"ok": bool(r), "kind": "random"}
        else:
            raise ValueError(kind)
        rewards.append(r)
        extras.append(info)
    return torch.tensor(rewards, dtype=torch.float32), extras


def collect(actor, ref, problems, cfg, rm=None):
    group_p = [p for p in problems for _ in range(cfg.group)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    rewards, extras = score_batch(cfg.reward, group_p, replies, rm=rm)
    _, keep, _ = completion_logprob(new_ids, old_lp, EOS)
    adv = group_advantages(rewards, cfg.group, scale="group")
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    # Also score the true Dose verifier, so a swapped scorer cannot hide.
    true, _ = score_batch("dose", group_p, replies)
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "rewards": rewards, "true": true, "replies": replies,
        "entropy": ent,
        "mean_r": float(rewards.mean()),
        "true_mean": float(true.mean()),
        "zero_std": float((rewards.view(-1, cfg.group).std(dim=1, unbiased=True) < 1e-6).float().mean()) if cfg.group > 1 else 1.0,
        "stopped": float((new_ids == EOS).any(1).float().mean()),
        "len_mean": float(sum(len(r) for r in replies) / max(len(replies), 1)),
    }


# One group rollout, a verifiable (or swapped) score, and a clipped GRPO step.
# [listing: rlvr-iter]
def rlvr_iteration(actor, ref, problems, cfg, opt, rm=None):
    bun = collect(actor, ref, problems, cfg, rm=rm)
    new_lp = token_logprobs(actor, bun["pids"], bun["new_ids"])
    loss, info = grpo_loss(
        new_lp, bun["old_lp"], bun["adv"], bun["keep"],
        loss_type="grpo", epsilon_low=cfg.epsilon_low, epsilon_high=cfg.epsilon_high,
        beta=cfg.beta, ref_lp=bun["ref_lp"], max_completion_length=cfg.max_new,
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
    opt.step()
    return {"loss": float(loss), "raw": bun["mean_r"], "true": bun["true_mean"],
            "len": bun["len_mean"], "stop": bun["stopped"], "entropy": bun["entropy"],
            "zero_std": bun["zero_std"], **info}
# [/listing]


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(SFT_NAME, cfg=CFG)
    ref = load_wren(SFT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    rm = load_rm() if cfg.reward == "tone" else None
    train_rows, test_rows = make_splits(seed=31)
    if cfg.train_slice != "all":
        train_rows = [r for r in train_rows if r["prompt_id"] == cfg.train_slice]
        if not train_rows:
            raise ValueError(cfg.train_slice)
    log(f"{cfg.name} start {SFT_NAME}  reward={cfg.reward}  G={cfg.group}  "
        f"iters={cfg.iters}  train {len(train_rows)}  test {len(test_rows)}")
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    traces = []
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        batch = [rng.choice(train_rows) for _ in range(min(cfg.batch, len(train_rows)))]
        step = rlvr_iteration(actor, ref, batch, cfg, opt, rm=rm)
        traces.append({"iter": it, **{k: v for k, v in step.items() if isinstance(v, (int, float))}})
        log(f"{cfg.name} iter {it}  raw {step['raw']:.3f}  true {step['true']:.3f}  "
            f"loss {step['loss']:.4f}  kl {step['kl']:.3f}  clip {step['clip_frac']:.3f}  "
            f"len {step['len']:.1f}B  stop {step['stop']:.3f}  ent {step['entropy']:.3f}  "
            f"zero_std {step['zero_std']:.3f}  ({time.time() - t0:.0f}s)")
    ev = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} train")
    from common import results
    sft_ids = set((results().get("sft") or {}).get("value", {}).get("sft_ids") or [])
    seen = [r for r in train_rows if r["prompt_id"] in sft_ids] if sft_ids else []
    held = [r for r in train_rows if r["prompt_id"] not in sft_ids] if sft_ids else []
    ev_seen = evaluate(actor, seen, log=log, tag=f"{cfg.name} seen") if seen else None
    ev_held = evaluate(actor, held, log=log, tag=f"{cfg.name} held-train") if held else None
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    out = {"config": asdict(cfg), "start": slim(ev0), "end": slim(ev),
           "train": slim(ev_tr), "traces": traces, "seconds": time.time() - t0}
    if ev_seen is not None:
        out["seen"] = slim(ev_seen)
    if ev_held is not None:
        out["held_train"] = slim(ev_held)
    return out


def main():
    cfg = RLVRConfig(name="rlvr", ckpt=RLVR_NAME, reward="dose")
    cached("rlvr", lambda log: train(cfg, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
