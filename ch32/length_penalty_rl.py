"""GRPO on the CoT start: a plain Dose reward, a length tax, and a length-only reward."""
import random
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    CFG, COT_NAME, EOS, LENPEN_NAME, LENREWARD_NAME, MAX_NEW, RL_NAME, SEED,
    cached, decode_reply, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from kiln.rewards.verifiers.dose import verify_dose
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages,
    grpo_loss, overlong_shaping, token_logprobs,
)
from reasoning_sft import eval_bundle, evaluate, slim, sft_rows_of
from traces import classify, process_ok


@dataclass
class RLConfig:
    name: str = "rl"
    ckpt: str = RL_NAME
    mode: str = "dose"          # dose, lenpen, lenreward
    group: int = 4
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = 0.04
    lr: float = 3e-5
    iters: int = 24
    batch: int = 4
    temperature: float = 1.0
    max_new: int = MAX_NEW
    seed: int = SEED
    grad_clip: float = 1.0
    cache_ratio: float = 0.45
    penalty: float = 0.8


# [listing: length-shape]
def shape_rewards(dose, lengths, cfg):
    """The training score. `dose` is the true verifier; length can tax it or replace it."""
    if cfg.mode == "dose":
        return dose
    if cfg.mode == "lenpen":
        tax = overlong_shaping(lengths, cfg.max_new, cfg.cache_ratio, cfg.penalty)
        return (dose - tax).clamp(min=0)
    if cfg.mode == "lenreward":
        return (lengths.float() / max(cfg.max_new, 1)).clamp(0, 1)
    raise ValueError(cfg.mode)
# [/listing]


def score_group(problems, replies, cfg):
    dose = []
    proc = []
    for problem, reply in zip(problems, replies):
        d, _ = verify_dose(problem, reply)
        p, _ = process_ok(problem, reply)
        dose.append(d)
        proc.append(p)
    dose = torch.tensor(dose, dtype=torch.float32)
    proc = torch.tensor(proc, dtype=torch.float32)
    lengths = torch.tensor([len(r) for r in replies], dtype=torch.float32)
    raw = shape_rewards(dose, lengths, cfg)
    return raw, dose, proc, lengths


def collect(actor, ref, problems, cfg):
    group_p = [p for p in problems for _ in range(cfg.group)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    raw, dose, proc, lengths = score_group(group_p, replies, cfg)
    _, keep, _ = completion_logprob(new_ids, old_lp, EOS)
    adv = group_advantages(raw, cfg.group, scale="group")
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "raw": float(raw.mean()), "true": float(dose.mean()),
        "process": float(proc.mean()), "entropy": ent,
        "len_mean": float(lengths.mean()),
        "zero_std": float((raw.view(-1, cfg.group).std(dim=1, unbiased=True) < 1e-6).float().mean()) if cfg.group > 1 else 1.0,
        "stopped": float((new_ids == EOS).any(1).float().mean()),
    }


def rl_iteration(actor, ref, problems, cfg, opt):
    bun = collect(actor, ref, problems, cfg)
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
    return {"loss": float(loss.detach()), "raw": bun["raw"], "true": bun["true"],
            "process": bun["process"], "len": bun["len_mean"], "stop": bun["stopped"],
            "entropy": bun["entropy"], "zero_std": bun["zero_std"], **info}


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(COT_NAME, cfg=CFG)
    ref = load_wren(COT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    train_rows, test_rows = make_splits(seed=31)
    sft_rows, held = sft_rows_of(train_rows)
    log(f"{cfg.name} start {COT_NAME}  mode={cfg.mode}  G={cfg.group}  "
        f"iters={cfg.iters}  train {len(train_rows)}  test {len(test_rows)}")
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    traces = []
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        batch = [rng.choice(train_rows) for _ in range(min(cfg.batch, len(train_rows)))]
        step = rl_iteration(actor, ref, batch, cfg, opt)
        traces.append({"iter": it, **{k: v for k, v in step.items() if isinstance(v, (int, float))}})
        log(f"{cfg.name} iter {it}  raw {step['raw']:.3f}  true {step['true']:.3f}  "
            f"proc {step['process']:.3f}  loss {step['loss']:.4f}  kl {step['kl']:.3f}  "
            f"len {step['len']:.1f}B  stop {step['stop']:.3f}  ent {step['entropy']:.3f}  "
            f"zero_std {step['zero_std']:.3f}  ({time.time() - t0:.0f}s)")
    ev = eval_bundle(actor, train_rows, test_rows, sft_rows, held, log, cfg.name)
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    ev.update({"config": asdict(cfg), "start": slim(ev0), "traces": traces,
               "seconds": time.time() - t0})
    return ev


def main():
    for cfg in (
        RLConfig(name="rl", ckpt=RL_NAME, mode="dose", seed=32),
        RLConfig(name="lenpen", ckpt=LENPEN_NAME, mode="lenpen", seed=33),
        RLConfig(name="lenreward", ckpt=LENREWARD_NAME, mode="lenreward", seed=34),
    ):
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
