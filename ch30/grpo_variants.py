"""Unit checks and the four main GRPO variants on Juno Tone.

The starting policy is `wren_ch27_sft`. The scorer is the Chapter 26 reward
model. There is no critic: advantages come from the other completions in the
same group. The four saved checkpoints are default GRPO, Dr. GRPO, DAPO and
GSPO. Try-its and the G=1 injection live in their own scripts.
"""
import copy
import random
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    CFG, DAPO_NAME, DR_NAME, EOS, GRPO_NAME, GSPO_NAME, MAX_NEW, SEED, SFT_NAME,
    cached, evaluate, load_rm, load_wren, prompt_ids, rm_scores, save_wren,
    slim, unique_prompts, decode_reply, words,
)
from kiln.rewards import count_params
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages,
    group_mean_std, grpo_loss, importance_weights, overlong_shaping,
    token_logprobs,
)


@dataclass
class GRPOConfig:
    name: str = "grpo"
    ckpt: str = GRPO_NAME
    group: int = 4
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = 0.04
    lr: float = 3e-5
    iters: int = 16
    batch: int = 4
    temperature: float = 1.0
    max_new: int = MAX_NEW
    n_epochs: int = 1
    scale: str = "group"
    loss_type: str = "grpo"
    level: str = "token"
    overlong: bool = False
    cache_ratio: float = 0.4
    overlong_penalty: float = 1.0
    length_tax: float = 0.0
    sapo_pos: float = 1.0
    sapo_neg: float = 1.05
    troll_cap: float | None = None
    seed: int = SEED
    grad_clip: float = 1.0


def unit_checks(log):
    """Identities and a TRL 1.18.0-faithful reimplementation, no Tone data."""
    torch.manual_seed(0)
    out = {}
    # Equal rewards, or a group of one, leave every advantage at zero.
    z = group_advantages(torch.tensor([2.0, 2.0, 2.0, 2.0]), group=4, scale="group")
    g1 = group_advantages(torch.tensor([1.0, 3.0, -2.0]), group=1, scale="group")
    log(f"unit equal-rewards  adv {z.tolist()}  G1 adv {g1.tolist()}")
    out["equal_zero"] = all(abs(x) < 1e-6 for x in z.tolist())
    out["g1_zero"] = all(abs(x) < 1e-6 for x in g1.tolist())
    # [1, 3] has mean 2 and unbiased std sqrt(2).
    pair = group_advantages(torch.tensor([1.0, 3.0]), group=2, scale="group")
    expected = torch.tensor([-1.0, 1.0]) / (2 ** 0.5 + 1e-4)
    log(f"unit pair  adv {pair.tolist()}  expected {expected.tolist()}")
    out["pair_max_diff"] = float((pair - expected).abs().max())
    raw = group_advantages(torch.tensor([1.0, 3.0]), group=2, scale="none")
    log(f"unit Dr pair  adv {raw.tolist()}")
    out["dr_pair"] = raw.tolist()
    # Ratio of 1: the clipped term is a no-op; GRPO loss is minus the mean advantage per sequence.
    B, T = 4, 6
    lp = torch.randn(B, T)
    keep = torch.ones(B, T)
    keep[:, -2:] = 0
    adv = torch.tensor([-1.2, -0.4, 0.4, 1.2])
    loss0, info0 = grpo_loss(lp, lp, adv, keep, loss_type="grpo", epsilon_low=0.2, epsilon_high=0.2)
    seq_mean = -adv.mean()
    log(f"unit ratio-at-one  loss {loss0.item():.4f}  minus_mean_A {seq_mean.item():.4f}  "
        f"ratio {info0['ratio']:.4f}  clip {info0['clip_frac']:.4f}")
    out["loss_at_one"] = float(loss0)
    out["minus_mean_A"] = float(seq_mean)
    out["ratio_at_one"] = info0["ratio"]
    # Push new log-probs far above old so every kept token ratio exceeds 1 + eps.
    new = lp + 2.0
    loss_hi, info_hi = grpo_loss(new, lp, torch.ones(B), keep, loss_type="grpo")
    log(f"unit large-ratio  mean_ratio {info_hi['ratio']:.3f}  clip_frac {info_hi['clip_frac']:.4f}  "
        f"loss {loss_hi.item():.4f}")
    out["large_ratio"] = info_hi["ratio"]
    out["large_clip_frac"] = info_hi["clip_frac"]
    out["large_loss"] = float(loss_hi)
    # Sequence-level ratio is the geometric mean of the token ratios (GSPO).
    keep_all = torch.ones(2, 3)
    new_lp = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    old_lp = torch.tensor([[0.0, -0.693147, 0.0], [0.0, 0.0, 0.0]])
    # Token ratios on row 0: 1, 2, 1. Geometric mean 2**(1/3).
    w = importance_weights(new_lp, old_lp, keep_all, level="sequence")
    geo = float(2 ** (1 / 3))
    log(f"unit GSPO geo-mean  {w[0, 0].item():.6f}  expected {geo:.6f}")
    out["gspo_geo"] = float(w[0, 0])
    out["gspo_expected"] = geo
    # Independent TRL 1.18.0-faithful reduction of the same tensors.
    ratio = (new - lp).exp()
    clipped = ratio.clamp(0.8, 1.2)
    adv_tok = torch.ones(B, 1)
    per = -torch.min(ratio * adv_tok, clipped * adv_tok)
    trl = ((per * keep).sum(-1) / keep.sum(-1).clamp(min=1)).mean()
    log(f"unit TRL-faithful  kiln {loss_hi.item():.6f}  trl {trl.item():.6f}  diff {abs(loss_hi.item() - trl.item()):.2e}")
    out["trl_diff"] = abs(float(loss_hi) - float(trl))
    # Dr. GRPO divides by B * max_new, not by the number of real tokens.
    loss_dr, _ = grpo_loss(lp, lp, adv, keep, loss_type="dr_grpo", max_completion_length=T)
    # At ratio 1, per-token loss is -A, summed over 4 kept tokens per row, divided by 4*6.
    expect_dr = -(adv * 4).sum() / (B * T)
    log(f"unit Dr.GRPO  loss {loss_dr.item():.4f}  expected {expect_dr.item():.4f}")
    out["dr_loss_diff"] = abs(float(loss_dr) - float(expect_dr))
    dapo, _ = grpo_loss(lp, lp, adv, keep, loss_type="dapo")
    expect_dapo = -(adv * 4).sum() / keep.sum()
    log(f"unit DAPO token-mean  loss {dapo.item():.4f}  expected {expect_dapo.item():.4f}")
    out["dapo_loss_diff"] = abs(float(dapo) - float(expect_dapo))
    log(f"unit summary  equal_zero {out['equal_zero']}  G1_zero {out['g1_zero']}  "
        f"pair_diff {out['pair_max_diff']:.2e}  trl_diff {out['trl_diff']:.2e}")
    return out


def collect(actor, ref, rm, messages, cfg):
    """Sample a group of completions for each prompt, score them, and form advantages."""
    group_msgs = [m for m in messages for _ in range(cfg.group)]
    pids = prompt_ids(messages).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    rewards = rm_scores(rm, group_msgs, replies)
    raw = rewards.clone()
    if cfg.length_tax:
        rewards = rewards - cfg.length_tax * torch.tensor([len(r) for r in replies], dtype=rewards.dtype)
    keep_lp, keep, lengths = completion_logprob(new_ids, old_lp, EOS)
    if cfg.overlong:
        rewards = rewards - overlong_shaping(lengths, cfg.max_new, cfg.cache_ratio, cfg.overlong_penalty)
    adv = group_advantages(rewards, cfg.group, scale=cfg.scale)
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    stopped = float((new_ids == EOS).any(1).float().mean())
    mean, std = group_mean_std(raw, cfg.group)
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "rewards": rewards, "raw": raw, "replies": replies,
        "lengths": lengths, "entropy": ent, "stopped": stopped,
        "mean_r": float(raw.mean()), "std_r": float(raw.std(unbiased=False) if raw.numel() > 1 else 0.0),
        "len_mean": float(sum(len(r) for r in replies) / max(len(replies), 1)),
        "words_mean": float(sum(words(r) for r in replies) / max(len(replies), 1)),
        "adv_std": float(adv.std()) if adv.numel() > 1 else 0.0,
        "group_std_mean": float(std.mean()),
        "zero_std_frac": float((std < 1e-6).float().mean()),
    }


# [listing: grpo-iter]
def grpo_iteration(actor, ref, rm, messages, cfg, opt):
    bun = collect(actor, ref, rm, messages, cfg)  # group rollout, no critic
    logs = {"raw": bun["mean_r"], "len": bun["len_mean"], "stop": bun["stopped"],
            "entropy": bun["entropy"], "zero_std": bun["zero_std_frac"]}
    for _ in range(cfg.n_epochs):
        new_lp = token_logprobs(actor, bun["pids"], bun["new_ids"])
        loss, info = grpo_loss(new_lp, bun["old_lp"], bun["adv"], bun["keep"],
            cfg.loss_type, cfg.epsilon_low, cfg.epsilon_high, cfg.beta, bun["ref_lp"],
            cfg.max_new, cfg.level, cfg.sapo_pos, cfg.sapo_neg, cfg.troll_cap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
        opt.step()
        logs.update({"loss": float(loss), "words": bun["words_mean"], **info})
    return logs
# [/listing]


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(SFT_NAME, cfg=CFG)
    ref = load_wren(SFT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    rm = load_rm()
    train_rows = unique_prompts("train")
    test_rows = unique_prompts("test")
    log(f"{cfg.name} start {SFT_NAME}  wren {actor.n_params()}  rm {count_params(rm)}  "
        f"train {len(train_rows)}  test {len(test_rows)}  G={cfg.group}  "
        f"scale={cfg.scale}  loss={cfg.loss_type}  level={cfg.level}  "
        f"eps={cfg.epsilon_low}/{cfg.epsilon_high}  beta={cfg.beta}")
    ev0 = evaluate(actor, rm, test_rows, log=log, tag=f"{cfg.name} start")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    traces = []
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        batch = rng.sample(train_rows, k=min(cfg.batch, len(train_rows)))
        messages = [r["message"] for r in batch]
        step = grpo_iteration(actor, ref, rm, messages, cfg, opt)
        traces.append({"iter": it, **{k: v for k, v in step.items() if isinstance(v, (int, float))}})
        log(f"{cfg.name} iter {it}  raw {step['raw']:.3f}  loss {step['loss']:.4f}  "
            f"kl {step['kl']:.3f}  clip {step['clip_frac']:.3f}  "
            f"len {step['len']:.1f}B  stop {step['stop']:.3f}  "
            f"ent {step['entropy']:.3f}  zero_std {step['zero_std']:.3f}  "
            f"({time.time() - t0:.0f}s)")
    ev = evaluate(actor, rm, test_rows, log=log, tag=f"{cfg.name} test")
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    return {
        "config": asdict(cfg),
        "start": slim(ev0),
        "end": slim(ev),
        "traces": traces,
        "seconds": time.time() - t0,
    }


VARIANTS = {
    "grpo": GRPOConfig(name="grpo", ckpt=GRPO_NAME, scale="group", loss_type="grpo", level="token"),
    "dr_grpo": GRPOConfig(name="dr_grpo", ckpt=DR_NAME, scale="none", loss_type="dr_grpo", level="token"),
    "dapo": GRPOConfig(name="dapo", ckpt=DAPO_NAME, scale="group", loss_type="dapo",
                       epsilon_high=0.28, overlong=True, cache_ratio=0.4, overlong_penalty=1.0),
    "gspo": GRPOConfig(name="gspo", ckpt=GSPO_NAME, scale="group", loss_type="grpo", level="sequence"),
}


def main():
    cached("units", unit_checks)
    for key, cfg in VARIANTS.items():
        cached(key, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
