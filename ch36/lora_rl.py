"""Short GRPO with full fine-tuning versus LoRA at ranks 1 and 4."""
import importlib.util
import random
import sys
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    BATCH, BETA, CFG, COT_NAME, EOS, FULL_NAME, GROUP, ITERS, LORA1_NAME,
    LORA4_NAME, LORA_LR, LORA_TARGETS, LR, MAX_NEW, SEED, WREN_PARAMS, cached,
    decode_reply, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.peft.lora_from_scratch import apply_lora, trainable
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages, grpo_loss,
    token_logprobs,
)
from stale_rl import score_batch

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_lora36", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
_spec_sft = importlib.util.spec_from_file_location("ch32_reasoning_sft_lora36", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim


@dataclass
class LoraCfg:
    name: str = "full"
    ckpt: str = FULL_NAME
    rank: int = 0
    lr: float = LR
    group: int = GROUP
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = BETA
    iters: int = ITERS
    batch: int = BATCH
    temperature: float = 1.0
    max_new: int = MAX_NEW
    seed: int = SEED
    grad_clip: float = 1.0


def wrap(model, rank):
    if not rank:
        n, frac = trainable(model)
        return model, n, frac, 0
    n_layers = apply_lora(model, target_modules=LORA_TARGETS, r=rank, alpha=2 * rank)
    n, frac = trainable(model)
    return model, n, frac, n_layers


def collect(actor, ref, problems, cfg):
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    group_p = [p for p in problems for _ in range(cfg.group)]
    gold, lengths = score_batch(group_p, replies)
    _, keep, _ = completion_logprob(new_ids, old_lp, EOS)
    adv = group_advantages(gold, cfg.group, scale="group")
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "gold": float(gold.mean()), "len_mean": float(lengths.mean()),
        "entropy": ent,
        "zero_std": float((gold.view(-1, cfg.group).std(dim=1, unbiased=True) < 1e-6).float().mean()) if cfg.group > 1 else 1.0,
        "stopped": float((new_ids == EOS).any(1).float().mean()),
    }


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    train_rows, test_rows = make_splits(seed=31)
    actor = load_wren(COT_NAME, cfg=CFG)
    actor, n_train, frac, n_layers = wrap(actor, cfg.rank)
    ref = load_wren(COT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW((p for p in actor.parameters() if p.requires_grad), lr=cfg.lr)
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    ev0tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} start-train")
    log(f"{cfg.name} start {COT_NAME}  rank={cfg.rank}  trainable {n_train}  "
        f"frac {frac:.6f}  layers {n_layers}  wren {WREN_PARAMS}  lr {cfg.lr}  iters {cfg.iters}")
    traces = []
    t0 = time.time()
    rng = random.Random(cfg.seed)
    for step in range(1, cfg.iters + 1):
        idx = rng.sample(range(len(train_rows)), cfg.batch)
        batch = [train_rows[i] for i in idx]
        bun = collect(actor, ref, batch, cfg)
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
        rec = {"iter": step, "loss": float(loss.detach()), "gold": bun["gold"],
               "len": bun["len_mean"], "entropy": bun["entropy"],
               "zero_std": bun["zero_std"], "stop": bun["stopped"], **info}
        traces.append(rec)
        log(f"{cfg.name} iter {step}  gold {rec['gold']:.3f}  loss {rec['loss']:.4f}  "
            f"kl {rec['kl']:.3f}  ratio {rec['ratio']:.3f}  "
            f"ent {rec['entropy']:.3f}  len {rec['len']:.1f}B  ({time.time() - t0:.0f}s)")
    ev = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} train")
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s  trainable {n_train}")
    return {
        "config": asdict(cfg), "trainable": n_train, "frac": frac, "layers": n_layers,
        "wren_params": WREN_PARAMS,
        "start": slim(ev0), "start_train": slim(ev0tr),
        "test": slim(ev), "train": slim(ev_tr),
        "traces": traces, "seconds": time.time() - t0,
    }


RECIPES = [
    LoraCfg(name="lora1", ckpt=LORA1_NAME, rank=1, lr=LORA_LR),
    LoraCfg(name="lora4", ckpt=LORA4_NAME, rank=4, lr=LORA_LR),
]


def main():
    for cfg in RECIPES:
        print(f"== {cfg.name}-rl ==")
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
