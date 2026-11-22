"""GRPO on the CoT clerk with a delayed rollout copy, official or inverted IS."""
import copy
import importlib.util
import random
import sys
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    BATCH, BETA, CFG, COT_NAME, EOS, GROUP, INJECT_NAME, ITERS, LAG2_NAME,
    LAG4_NAME, LR, MAX_NEW, SEED, SYNC_NAME, cached, decode_reply, load_wren,
    prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages, grpo_loss,
    token_logprobs,
)
from kiln.rl.cost_model import invert_behavior_lp

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_rl36", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
from traces import process_ok  # noqa: E402
_spec_sft = importlib.util.spec_from_file_location("ch32_reasoning_sft_36", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim


@dataclass
class RLConfig:
    name: str = "sync"
    ckpt: str = SYNC_NAME
    lag: int = 0
    invert: bool = False
    group: int = GROUP
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = BETA
    lr: float = LR
    iters: int = ITERS
    batch: int = BATCH
    temperature: float = 1.0
    max_new: int = MAX_NEW
    seed: int = SEED
    grad_clip: float = 1.0


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore(model, snap):
    model.load_state_dict(snap)


def score_batch(problems, replies):
    gold, lengths = [], []
    for problem, reply in zip(problems, replies):
        ok, _ = process_ok(problem, reply)
        gold.append(1.0 if ok else 0.0)
        lengths.append(len(reply or ""))
    return torch.tensor(gold), torch.tensor(lengths, dtype=torch.float32)


def collect(rollout, actor, ref, problems, cfg, invert):
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(rollout, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        behavior_lp = token_logprobs(rollout, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    group_p = [p for p in problems for _ in range(cfg.group)]
    gold, lengths = score_batch(group_p, replies)
    _, keep, _ = completion_logprob(new_ids, behavior_lp, EOS)
    adv = group_advantages(gold, cfg.group, scale="group")
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    return {
        "pids": pids, "new_ids": new_ids, "behavior_lp": behavior_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "gold": float(gold.mean()), "len_mean": float(lengths.mean()),
        "entropy": ent,
        "zero_std": float((gold.view(-1, cfg.group).std(dim=1, unbiased=True) < 1e-6).float().mean()) if cfg.group > 1 else 1.0,
        "stopped": float((new_ids == EOS).any(1).float().mean()),
        "invert": invert,
    }


def rl_iteration(rollout, actor, ref, problems, cfg, opt, invert):
    bun = collect(rollout, actor, ref, problems, cfg, invert)
    new_lp = token_logprobs(actor, bun["pids"], bun["new_ids"])
    old_lp = invert_behavior_lp(new_lp, bun["behavior_lp"]) if invert else bun["behavior_lp"]
    loss, info = grpo_loss(
        new_lp, old_lp, bun["adv"], bun["keep"],
        loss_type="grpo", epsilon_low=cfg.epsilon_low, epsilon_high=cfg.epsilon_high,
        beta=cfg.beta, ref_lp=bun["ref_lp"], max_completion_length=cfg.max_new,
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
    opt.step()
    return {
        "loss": float(loss.detach()),
        "gold": bun["gold"], "len": bun["len_mean"], "stop": bun["stopped"],
        "entropy": bun["entropy"], "zero_std": bun["zero_std"],
        "invert": invert, **info,
    }


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    train_rows, test_rows = make_splits(seed=31)
    actor = load_wren(COT_NAME, cfg=CFG)
    ref = load_wren(COT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    rollout = copy.deepcopy(actor)
    rollout.eval()
    for p in rollout.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=cfg.lr)
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    ev0tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} start-train")
    buf = [snapshot(actor)]
    traces = []
    t0 = time.time()
    log(f"{cfg.name} start {COT_NAME}  lag={cfg.lag}  invert={int(cfg.invert)}  "
        f"G={cfg.group}  iters={cfg.iters}  beta={cfg.beta}  pool {len(train_rows)}  test {len(test_rows)}")
    rng = random.Random(cfg.seed)
    for step in range(1, cfg.iters + 1):
        idx = rng.sample(range(len(train_rows)), cfg.batch)
        batch = [train_rows[i] for i in idx]
        # Load the rollout copy from lag steps ago (the start weights until the buffer is deep enough).
        lag_i = min(cfg.lag, len(buf) - 1)
        restore(rollout, buf[-(lag_i + 1)] if lag_i else buf[-1])
        # lag 0 uses the live actor for rollout, not a stale copy.
        src = actor if cfg.lag == 0 else rollout
        rec = rl_iteration(src, actor, ref, batch, cfg, opt, cfg.invert)
        rec["iter"] = step
        rec["lag"] = lag_i if cfg.lag else 0
        traces.append(rec)
        buf.append(snapshot(actor))
        if len(buf) > cfg.lag + 2:
            buf.pop(0)
        log(f"{cfg.name} iter {step}  gold {rec['gold']:.3f}  loss {rec['loss']:.4f}  "
            f"kl {rec['kl']:.3f}  ratio {rec['ratio']:.3f}  clip {rec['clip_frac']:.3f}  "
            f"lag {rec['lag']}  ent {rec['entropy']:.3f}  len {rec['len']:.1f}B  "
            f"zero_std {rec['zero_std']:.3f}  ({time.time() - t0:.0f}s)")
    ev = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} train")
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    return {
        "config": asdict(cfg),
        "start": slim(ev0), "start_train": slim(ev0tr),
        "test": slim(ev), "train": slim(ev_tr),
        "traces": traces, "seconds": time.time() - t0,
    }


RECIPES = [
    RLConfig(name="sync", ckpt=SYNC_NAME, lag=0, invert=False),
    RLConfig(name="lag2", ckpt=LAG2_NAME, lag=2, invert=False),
    RLConfig(name="lag4", ckpt=LAG4_NAME, lag=4, invert=False),
    RLConfig(name="inject", ckpt=INJECT_NAME, lag=4, invert=True),
]


def main():
    for cfg in RECIPES:
        print(f"== {cfg.name}-rl ==")
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
