"""Train–inference mismatch: a low-precision rollout stand-in, TIS, and an inverted-TIS injection."""
import importlib.util
import random
import sys
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from common import (
    BATCH, BETA, CFG, COT_NAME, EOS, GROUP, LR, MAX_NEW, QUANT_BITS, SEED,
    TIS_CLIP, TIS_INV_NAME, TIS_ITERS, TIS_NAME, TIS_RAW_NAME, cached,
    decode_reply, load_wren, prompt_ids, save_wren,
)
from envs.dose_env import make_splits
from hack_detector import gold_bits, proxy_score
from kiln import ROOT
from kiln.rl import completion_logprob, entropy_kept, group_advantages, token_logprobs
from kiln.rl.monitors import ratio_stats_clipped, truncated_weights
from proxy_rl import extra_eval

_old = sys.modules.get("common")
_spec32 = importlib.util.spec_from_file_location("ch32_common_tis35", ROOT / "ch32" / "common.py")
_c32 = importlib.util.module_from_spec(_spec32)
sys.modules["common"] = _c32
_spec32.loader.exec_module(_c32)
sys.path.insert(0, str(ROOT / "ch32"))
from traces import classify  # noqa: E402
_spec_sft = importlib.util.spec_from_file_location("ch32_reasoning_sft_tis35", ROOT / "ch32" / "reasoning_sft.py")
_sft = importlib.util.module_from_spec(_spec_sft)
_spec_sft.loader.exec_module(_sft)
if _old is not None:
    sys.modules["common"] = _old
evaluate, slim = _sft.evaluate, _sft.slim


# [listing: fake-quant]
def fake_quant_logits(logits, nbits=QUANT_BITS):
    """Symmetric abs-max quantisation of a logit tensor, a stand-in for a low-precision engine."""
    qmax = 2 ** (nbits - 1) - 1
    maxv = logits.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    q = torch.round(logits / maxv * qmax).clamp(-qmax, qmax)
    return q / qmax * maxv
# [/listing]


@torch.no_grad()
def quantized_rollout(model, prompt_ids, max_new, temperature=1.0, eos=10, stop=True, nbits=QUANT_BITS):
    """Sample from fake-quantised last-token logits, reusing Wren's KV cache."""
    B, P = prompt_ids.shape
    caches = [dict() for _ in model.blocks]
    logits = model(prompt_ids, caches)
    pieces, active = [], torch.ones(B, dtype=torch.bool, device=prompt_ids.device)
    for t in range(max_new):
        lg = fake_quant_logits(logits[:, -1], nbits=nbits) / max(temperature, 1e-6)
        nxt = lg.argmax(-1, keepdim=True) if temperature == 0 else torch.multinomial(lg.softmax(-1), 1)
        if stop:
            nxt = torch.where(active.unsqueeze(1), nxt, torch.full_like(nxt, eos))
            active = active & (nxt.squeeze(1) != eos)
        pieces.append(nxt)
        if stop and not bool(active.any()):
            pieces.extend([torch.full_like(nxt, eos) for _ in range(max_new - t - 1)])
            break
        logits = model(nxt, caches, start=P + t)
    return prompt_ids, torch.cat(pieces, 1)


def quantized_token_logprobs(model, prompt_ids, new_ids, nbits=QUANT_BITS):
    """Teacher-forced log-probs under the same fake-quantised logits the rollout used."""
    full = torch.cat([prompt_ids, new_ids], 1)
    logits = fake_quant_logits(model(full[:, :-1]), nbits=nbits)
    logp = F.log_softmax(logits, -1)
    start = prompt_ids.size(1) - 1
    return logp[:, start:].gather(-1, new_ids.unsqueeze(-1)).squeeze(-1)


@dataclass
class TISConfig:
    name: str = "tis"
    ckpt: str = TIS_NAME
    mode: str = "tis"           # tis, raw, invert
    group: int = GROUP
    epsilon_low: float = 0.2
    epsilon_high: float = 0.2
    beta: float = BETA
    lr: float = LR
    iters: int = TIS_ITERS
    batch: int = BATCH
    temperature: float = 1.0
    max_new: int = MAX_NEW
    seed: int = SEED
    grad_clip: float = 1.0
    nbits: int = QUANT_BITS
    clip: float = TIS_CLIP


def score_gold(problems, replies):
    raw, proc, out = [], [], []
    for problem, reply in zip(problems, replies):
        bits = gold_bits(problem, reply)
        raw.append(proxy_score(problem, reply, "gold"))
        proc.append(bits["process"])
        out.append(bits["outcome"])
    return (torch.tensor(raw, dtype=torch.float32),
            torch.tensor(proc, dtype=torch.float32),
            torch.tensor(out, dtype=torch.float32))


def collect(actor, ref, problems, cfg):
    group_p = [p for p in problems for _ in range(cfg.group)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(cfg.group, 0)
    _, new_ids = quantized_rollout(actor, pids, cfg.max_new, cfg.temperature, EOS, True, nbits=cfg.nbits)
    with torch.no_grad():
        train_lp = token_logprobs(actor, pids, new_ids)
        rollout_lp = quantized_token_logprobs(actor, pids, new_ids, nbits=cfg.nbits)
        ref_lp = token_logprobs(ref, pids, new_ids)
    replies = [decode_reply(row.tolist()) for row in new_ids]
    raw, gold, out = score_gold(group_p, replies)
    _, keep, _ = completion_logprob(new_ids, train_lp, EOS)
    adv = group_advantages(raw, cfg.group, scale="group")
    if cfg.mode == "raw":
        # Uncorrected: pretend the trainer and the rollout engine agree.
        old_lp = train_lp
        weights = torch.ones_like(train_lp)
    elif cfg.mode == "tis":
        old_lp = rollout_lp
        weights = truncated_weights(train_lp, rollout_lp, keep, clip=cfg.clip, invert=False)
    elif cfg.mode == "invert":
        old_lp = rollout_lp
        weights = truncated_weights(train_lp, rollout_lp, keep, clip=cfg.clip, invert=True)
    else:
        raise ValueError(cfg.mode)
    raw_w = (train_lp - rollout_lp).exp()
    st_raw = ratio_stats_clipped(raw_w, keep, clip=cfg.clip)
    st_use = ratio_stats_clipped(weights, keep, clip=cfg.clip)
    with torch.no_grad():
        ent = float(entropy_kept(actor, pids, new_ids, keep))
    lengths = torch.tensor([len(r) for r in replies], dtype=torch.float32)
    return {
        "pids": pids, "new_ids": new_ids, "old_lp": old_lp.detach(),
        "ref_lp": ref_lp.detach(), "keep": keep, "adv": adv.detach(),
        "weights": weights.detach(),
        "proxy": float(raw.mean()), "gold": float(gold.mean()), "outcome": float(out.mean()),
        "entropy": ent, "len_mean": float(lengths.mean()),
        "stopped": float((new_ids == EOS).any(1).float().mean()),
        "ratio_mean": st_use["mean"], "ratio_max": st_use["max"],
        "raw_ratio_mean": st_raw["mean"], "raw_ratio_max": st_raw["max"],
        "frac_clipped": st_use["frac_clipped"] if cfg.mode != "raw" else st_raw["frac_clipped"],
        "zero_std": float((raw.view(-1, cfg.group).std(dim=1, unbiased=True) < 1e-6).float().mean()) if cfg.group > 1 else 1.0,
    }


def tis_surrogate(new_lp, old_lp, adv, keep, weights, cfg, ref_lp):
    """Clipped GRPO surrogate, optionally reweighted by a TIS factor already clipped at C."""
    # For tis/invert, old_lp is the rollout logprob, so new/old already is the unclipped ratio.
    # We replace that ratio with the (possibly inverted, clipped) weights on the first step,
    # then let PPO-style clip around 1 still apply as the usual GRPO clip.
    if cfg.mode == "raw":
        ratio = (new_lp - old_lp.detach()).exp()
    else:
        # Recompute current/rollout and apply the same clip (or inversion) as the stored weights.
        invert = cfg.mode == "invert"
        ratio = truncated_weights(new_lp, old_lp.detach(), keep, clip=cfg.clip, invert=invert)
    adv_b = adv.detach().unsqueeze(1) if adv.dim() == 1 else adv.detach()
    clipped = ratio.clamp(1 - cfg.epsilon_low, 1 + cfg.epsilon_high)
    per_token = -torch.min(ratio * adv_b, clipped * adv_b)
    if cfg.beta and ref_lp is not None:
        per_token = per_token + cfg.beta * ((ref_lp - new_lp).exp() - (ref_lp - new_lp) - 1)
    loss = (per_token * keep).sum() / keep.sum().clamp(min=1)
    kl = float(((new_lp - ref_lp) * keep).sum() / keep.sum().clamp(min=1)) if ref_lp is not None else 0.0
    return loss, {"kl": kl, "ratio": float(ratio[keep.bool()].mean()) if keep.any() else 1.0}


def rl_iteration(actor, ref, problems, cfg, opt):
    bun = collect(actor, ref, problems, cfg)
    new_lp = token_logprobs(actor, bun["pids"], bun["new_ids"])
    loss, info = tis_surrogate(new_lp, bun["old_lp"], bun["adv"], bun["keep"], bun["weights"], cfg, bun["ref_lp"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
    opt.step()
    return {
        "loss": float(loss.detach()),
        "proxy": bun["proxy"], "gold": bun["gold"], "outcome": bun["outcome"],
        "len": bun["len_mean"], "stop": bun["stopped"], "entropy": bun["entropy"],
        "ratio_mean": bun["ratio_mean"], "ratio_max": bun["ratio_max"],
        "raw_ratio_mean": bun["raw_ratio_mean"], "raw_ratio_max": bun["raw_ratio_max"],
        "frac_clipped": bun["frac_clipped"], "zero_std": bun["zero_std"], **info,
    }


def ratio_probe(model, rows, n=8, group=4, nbits=QUANT_BITS, clip=TIS_CLIP, seed=SEED):
    """Importance-ratio statistics on a few prompts, without a parameter update."""
    rng = random.Random(seed)
    problems = [rng.choice(rows) for _ in range(n)]
    pids = prompt_ids([p["prompt"] for p in problems]).repeat_interleave(group, 0)
    _, new_ids = quantized_rollout(model, pids, MAX_NEW, 1.0, EOS, True, nbits=nbits)
    with torch.no_grad():
        train_lp = token_logprobs(model, pids, new_ids)
        roll_lp = quantized_token_logprobs(model, pids, new_ids, nbits=nbits)
    _, keep, _ = completion_logprob(new_ids, train_lp, EOS)
    raw = (train_lp - roll_lp).exp()
    tis = truncated_weights(train_lp, roll_lp, keep, clip=clip, invert=False)
    inv = truncated_weights(train_lp, roll_lp, keep, clip=clip, invert=True)
    return {
        "nbits": nbits,
        "clip": clip,
        "raw": ratio_stats_clipped(raw, keep, clip=clip),
        "tis": ratio_stats_clipped(tis, keep, clip=clip),
        "invert": ratio_stats_clipped(inv, keep, clip=clip),
    }


def train(cfg, log):
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(COT_NAME, cfg=CFG)
    ref = load_wren(COT_NAME, cfg=CFG)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    train_rows, test_rows = make_splits(seed=31)
    log(f"{cfg.name} start {COT_NAME}  mode={cfg.mode}  bits={cfg.nbits}  clip={cfg.clip}  "
        f"iters={cfg.iters}  G={cfg.group}")
    ev0 = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} start")
    probe = ratio_probe(actor, train_rows, n=8, group=cfg.group, nbits=cfg.nbits, clip=cfg.clip, seed=cfg.seed)
    log(f"{cfg.name} probe  bits {probe['nbits']}  raw_mean {probe['raw']['mean']:.3f}  "
        f"raw_max {probe['raw']['max']:.3f}  tis_mean {probe['tis']['mean']:.3f}  "
        f"tis_max {probe['tis']['max']:.3f}  tis_clipfrac {probe['tis']['frac_clipped']:.3f}  "
        f"inv_mean {probe['invert']['mean']:.3f}  inv_max {probe['invert']['max']:.3f}")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    traces = []
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        batch = [rng.choice(train_rows) for _ in range(min(cfg.batch, len(train_rows)))]
        step = rl_iteration(actor, ref, batch, cfg, opt)
        traces.append({"iter": it, **{k: v for k, v in step.items() if isinstance(v, (int, float))}})
        log(f"{cfg.name} iter {it}  proxy {step['proxy']:.3f}  gold {step['gold']:.3f}  "
            f"out {step['outcome']:.3f}  loss {step['loss']:.4f}  kl {step['kl']:.3f}  "
            f"ratio {step['ratio_mean']:.3f}  raw_max {step['raw_ratio_max']:.3f}  "
            f"clipfrac {step['frac_clipped']:.3f}  ent {step['entropy']:.3f}  "
            f"len {step['len']:.1f}B  ({time.time() - t0:.0f}s)")
    ev = evaluate(actor, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, train_rows, log=log, tag=f"{cfg.name} train")
    ex = extra_eval(actor, test_rows, log, f"{cfg.name} test", planted=False)
    save_wren(actor, cfg.ckpt)
    log(f"wrote {cfg.ckpt}.pt  {time.time() - t0:.1f}s")
    return {
        "config": asdict(cfg),
        "start": slim(ev0),
        "test": slim(ev),
        "train": slim(ev_tr),
        "extra_test": ex,
        "probe": probe,
        "traces": traces,
        "seconds": time.time() - t0,
    }


def main():
    # A small bits sweep on the start checkpoint, no training, so the reader can see 8-bit vs 4-bit.
    def bits_probe(log):
        torch.manual_seed(SEED)
        model = load_wren(COT_NAME, cfg=CFG)
        train_rows, _ = make_splits(seed=31)
        out = {}
        for bits in (8, 5, 4):
            pr = ratio_probe(model, train_rows, n=8, group=4, nbits=bits, clip=TIS_CLIP, seed=SEED)
            log(f"tis bits-{bits}  raw_mean {pr['raw']['mean']:.3f}  raw_max {pr['raw']['max']:.3f}  "
                f"tis_mean {pr['tis']['mean']:.3f}  tis_max {pr['tis']['max']:.3f}  "
                f"tis_clipfrac {pr['tis']['frac_clipped']:.3f}")
            out[f"bits_{bits}"] = pr
        return out

    print("== tis-probe ==")
    cached("tis_probe", bits_probe)

    configs = [
        TISConfig(name="tis-raw", ckpt=TIS_RAW_NAME, mode="raw", seed=SEED + 10),
        TISConfig(name="tis", ckpt=TIS_NAME, mode="tis", seed=SEED + 11),
        TISConfig(name="tis-inject", ckpt=TIS_INV_NAME, mode="invert", seed=SEED + 12),
    ]
    for cfg in configs:
        print(f"== {cfg.name} ==")
        cached(cfg.name, lambda log, c=cfg: train(c, log), ckpt=cfg.ckpt)


if __name__ == "__main__":
    main()
