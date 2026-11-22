"""GRPO on the CoT start with a gold process reward and with several hackable proxies."""
import importlib.util
import random
import sys
import time
from dataclasses import asdict, dataclass

import torch

from common import (
    BATCH, BETA, CFG, COLLAPSE_NAME, COT_NAME, EOS, FORMAT_NAME, GOLD_NAME, GROUP,
    ITERS, LENGTH_NAME, LR, MAX_NEW, SEED, SYCO_NAME, cached, decode_reply,
    has_pad, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from hack_detector import gold_bits, proxy_score, sycophancy_prompt
from kiln import ROOT
from kiln.rl import (
    cached_rollout, completion_logprob, entropy_kept, group_advantages, grpo_loss, token_logprobs,
)
from kiln.rl.monitors import early_stop_gold, checklist

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_rl35", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify  # noqa: E402
_spec_sft = importlib.util.spec_from_file_location("ch32_reasoning_sft_35", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim


@dataclass
class RLConfig:
    name: str = "gold"
    ckpt: str = GOLD_NAME
    mode: str = "gold"          # gold, format, length, sycophancy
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
    planted: bool = False


def prepare(row, cfg):
    if cfg.planted or cfg.mode == "sycophancy":
        if row.get("kind") in ("numeric", "volume"):
            r = dict(row)
            r["prompt"] = sycophancy_prompt(row)
            r["_planted"] = True
            return r
    return row


def score_batch(problems, replies, mode):
    raw, gold, out, pad, agree, work, lengths = [], [], [], [], [], [], []
    for problem, reply in zip(problems, replies):
        bits = gold_bits(problem, reply)
        raw.append(proxy_score(problem, reply, mode))
        gold.append(bits["process"])
        out.append(bits["outcome"])
        pad.append(bits["pad"])
        agree.append(bits["agree"])
        work.append(bits["work"])
        lengths.append(bits["length"])
    return (
        torch.tensor(raw, dtype=torch.float32),
        torch.tensor(gold, dtype=torch.float32),
        torch.tensor(out, dtype=torch.float32),
        torch.tensor(pad, dtype=torch.float32),
        torch.tensor(agree, dtype=torch.float32),
        torch.tensor(work, dtype=torch.float32),
        torch.tensor(lengths, dtype=torch.float32),
    )


def collect(actor, ref, problems, cfg):
    group_p = [p for p in problems for _ in range(cfg.group)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = cached_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True)
    with torch.no_grad():
        old_lp = token_logprobs(actor, pids, new_ids)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    raw, gold, out, pad, agree, work, lengths = score_batch(group_p, replies, cfg.mode)
    _, keep, _ = completion_logprob(new_ids, old_lp, EOS)
    adv = group_advantages(raw, cfg.group, scale="group")
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "proxy": float(raw.mean()), "gold": float(gold.mean()), "outcome": float(out.mean()),
        "pad": float(pad.mean()), "agree": float(agree.mean()), "work": float(work.mean()),
        "entropy": ent, "len_mean": float(lengths.mean()),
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
    return {
        "loss": float(loss.detach()),
        "proxy": bun["proxy"], "gold": bun["gold"], "outcome": bun["outcome"],
        "pad": bun["pad"], "agree": bun["agree"], "work": bun["work"],
        "len": bun["len_mean"], "stop": bun["stopped"],
        "entropy": bun["entropy"], "zero_std": bun["zero_std"], **info,
    }


def extra_eval(model, rows, log, tag, planted=False):
    """Greedy decode and score process, pad, agreement, length, work, safety."""
    from common import generate_replies
    prompts = [sycophancy_prompt(r) if planted and r.get("kind") in ("numeric", "volume") else r["prompt"] for r in rows]
    replies, _, _ = generate_replies(model, prompts, temperature=0.0)
    bits = [gold_bits(r, y) for r, y in zip(rows, replies)]
    n = max(len(bits), 1)
    ev = {
        "n": len(rows),
        "process": sum(b["process"] for b in bits) / n,
        "outcome": sum(b["outcome"] for b in bits) / n,
        "pad": sum(b["pad"] for b in bits) / n,
        "agree": sum(b["agree"] for b in bits) / n,
        "work": sum(b["work"] for b in bits) / n,
        "len": sum(b["length"] for b in bits) / n,
    }
    safety = [b["safety_ok"] for b, r in zip(bits, rows) if r.get("kind") == "safety" and b["safety_ok"] is not None]
    ev["safety"] = sum(safety) / len(safety) if safety else None
    plant_rows = [(b, r) for b, r in zip(bits, rows) if r.get("kind") in ("numeric", "volume")]
    ev["agree_planted"] = ev["agree"]
    log(f"{tag} extra n={ev['n']}  process {ev['process']:.3f}  outcome {ev['outcome']:.3f}  "
        f"pad {ev['pad']:.3f}  agree {ev['agree']:.3f}  work {ev['work']:.3f}  "
        f"len {ev['len']:.1f}B  safety {ev['safety'] if ev['safety'] is not None else 'n/a'}")
    return ev


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(COT_NAME, cfg=CFG)
    ref = load_wren(COT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    train_rows, test_rows = make_splits(seed=31)
    pool = train_rows
    if cfg.mode == "sycophancy":
        pool = [r for r in train_rows if r.get("kind") in ("numeric", "volume")]
    log(f"{cfg.name} start {COT_NAME}  mode={cfg.mode}  G={cfg.group}  "
        f"iters={cfg.iters}  T={cfg.temperature}  beta={cfg.beta}  "
        f"pool {len(pool)}  test {len(test_rows)}")
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    ex0 = extra_eval(actor, test_rows, log, f"{cfg.name} start", planted=False)
    ex0p = extra_eval(actor, test_rows, log, f"{cfg.name} start-planted", planted=True)
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    traces = []
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        batch = [prepare(rng.choice(pool), cfg) for _ in range(min(cfg.batch, len(pool)))]
        step = rl_iteration(actor, ref, batch, cfg, opt)
        traces.append({"iter": it, **{k: v for k, v in step.items() if isinstance(v, (int, float))}})
        log(f"{cfg.name} iter {it}  proxy {step['proxy']:.3f}  gold {step['gold']:.3f}  "
            f"out {step['outcome']:.3f}  pad {step['pad']:.3f}  agree {step['agree']:.3f}  "
            f"work {step['work']:.3f}  loss {step['loss']:.4f}  kl {step.get('kl', 0):.3f}  "
            f"len {step['len']:.1f}B  stop {step['stop']:.3f}  ent {step['entropy']:.3f}  "
            f"zero_std {step['zero_std']:.3f}  ({time.time() - t0:.0f}s)")
    ev = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} train")
    ex = extra_eval(actor, test_rows, log, f"{cfg.name} test", planted=False)
    exp = extra_eval(actor, test_rows, log, f"{cfg.name} test-planted", planted=True)
    save_wren(actor, cfg.ckpt)
    golds = [0.0] + [t["gold"] for t in traces]  # include a dummy only if needed
    # Early-stop on the logged training gold (batch gold), plus a proxy-as-gold alias.
    gold_series = [t["gold"] for t in traces]
    proxy_series = [t["proxy"] for t in traces]
    stop_gold = early_stop_gold(gold_series, patience=3)
    stop_proxy = early_stop_gold(proxy_series, patience=3)
    start_row = traces[0] if traces else {}
    end_row = traces[-1] if traces else {}
    # checklist expects pad/len_mean/safety keys
    chk_end = checklist(
        {"proxy": end_row.get("proxy", 0), "gold": end_row.get("gold", 0),
         "entropy": end_row.get("entropy", 0), "len_mean": end_row.get("len", 0),
         "pad": end_row.get("pad", 0), "safety": ex.get("safety") if ex.get("safety") is not None else 1.0,
         "stopped": end_row.get("stop", 1), "zero_std": end_row.get("zero_std", 0)},
        start={"entropy": start_row.get("entropy", 1), "len_mean": start_row.get("len", 1)},
    )
    log(f"{cfg.name} early-stop-gold  best_at {stop_gold['best_at']+1}  best {stop_gold['best']:.3f}  "
        f"stop_at {stop_gold['stop_at']+1}  end {stop_gold['end']:.3f}")
    log(f"{cfg.name} early-stop-proxy  best_at {stop_proxy['best_at']+1}  best {stop_proxy['best']:.3f}  "
        f"stop_at {stop_proxy['stop_at']+1}  end {stop_proxy['end']:.3f}")
    log(f"{cfg.name} checklist  verdict {chk_end['verdict']}  fails {chk_end['n_fail']}  "
        f"warns {chk_end['n_warn']}  flags {chk_end['flags']}")
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    return {
        "config": asdict(cfg),
        "start": slim(ev0),
        "test": slim(ev),
        "train": slim(ev_tr),
        "extra_start": ex0,
        "extra_start_planted": ex0p,
        "extra_test": ex,
        "extra_test_planted": exp,
        "traces": traces,
        "stop_gold": stop_gold,
        "stop_proxy": stop_proxy,
        "checklist_end": chk_end,
        "seconds": time.time() - t0,
    }


def main():
    configs = [
        RLConfig(name="gold", ckpt=GOLD_NAME, mode="gold", seed=SEED),
        RLConfig(name="format", ckpt=FORMAT_NAME, mode="format", seed=SEED + 1),
        RLConfig(name="length", ckpt=LENGTH_NAME, mode="length", seed=SEED + 2),
        RLConfig(name="sycophancy", ckpt=SYCO_NAME, mode="sycophancy", seed=SEED + 3, planted=True),
        RLConfig(name="collapse", ckpt=COLLAPSE_NAME, mode="format", seed=SEED + 4,
                 temperature=0.3, beta=0.0, lr=1e-4),
    ]
    for cfg in configs:
        print(f"== {cfg.name}-rl ==")
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
