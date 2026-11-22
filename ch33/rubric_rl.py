"""GRPO on the CoT start with an official rubric, outcome only, a process-blind rubric, and format only."""
import random
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    BLIND_NAME, CFG, COT_NAME, EOS, FORMAT_NAME, MAX_NEW, OUTCOME_NAME, RUBRIC_NAME, SEED,
    cached, decode_reply, load_wren, prompt_ids, save_wren,
)
from dose_rubrics import dose_rubric, format_rubric, outcome_rubric
from envs.dose_env import make_splits
from kiln import ROOT
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages,
    grpo_loss, token_logprobs,
)

import importlib.util
import sys

# Load Chapter 32 helpers without letting them steal this chapter's `common`.
_old_common = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_rl", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify  # noqa: E402
_spec_sft = importlib.util.spec_from_file_location(
    "ch32_reasoning_sft", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old_common is not None:
    sys.modules["common"] = _old_common
eval_bundle, evaluate, slim, sft_rows_of = (
    _sft.eval_bundle, _sft.evaluate, _sft.slim, _sft.sft_rows_of)


@dataclass
class RLConfig:
    name: str = "rubric"
    ckpt: str = RUBRIC_NAME
    mode: str = "rubric"       # rubric, outcome, blind, format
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


def make_rubric(mode):
    if mode == "rubric":
        return dose_rubric(process=True)
    if mode == "outcome":
        return outcome_rubric()
    if mode == "blind":
        return dose_rubric(process=False)
    if mode == "format":
        return format_rubric()
    raise ValueError(mode)


# [listing: rubric-reward]
def shape_rewards(problems, replies, mode):
    """Training score: official rubric, outcome only, process-blind rubric, or format only."""
    rub = make_rubric(mode)
    raw, true_out, true_proc = [], [], []
    for problem, reply in zip(problems, replies):
        s, _ = rub.score(problem, reply)
        clf = classify(problem, reply)
        raw.append(s)
        true_out.append(clf["outcome"])
        true_proc.append(clf["process"])
    return (torch.tensor(raw, dtype=torch.float32),
            torch.tensor(true_out, dtype=torch.float32),
            torch.tensor(true_proc, dtype=torch.float32))
# [/listing]


def collect(actor, ref, problems, cfg):
    group_p = [p for p in problems for _ in range(cfg.group)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    raw, dose, proc = shape_rewards(group_p, replies, cfg.mode)
    lengths = torch.tensor([len(r) for r in replies], dtype=torch.float32)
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
        RLConfig(name="rubric", ckpt=RUBRIC_NAME, mode="rubric", seed=33),
        RLConfig(name="outcome", ckpt=OUTCOME_NAME, mode="outcome", seed=34),
        RLConfig(name="blind", ckpt=BLIND_NAME, mode="blind", seed=35),
        RLConfig(name="format", ckpt=FORMAT_NAME, mode="format", seed=36),
    ):
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
