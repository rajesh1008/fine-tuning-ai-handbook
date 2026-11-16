"""Three short variations: a leave-one-out baseline, GRPO-style std normalisation, and a binary-reward variance check."""
import random
import torch
from common import *
from kiln.rl.pg_core import flat_grads

DRAWS = 24


def leave_one_out(rewards, group):
    g = rewards.view(-1, group)
    # each completion's baseline is the mean of the other group-1 completions
    tot = g.sum(1, keepdim=True)
    base = (tot - g) / max(group - 1, 1)
    return (g - base).reshape_as(rewards)


def var_of(kind_fn, log, label, reward_kind="shifted"):
    model = load("wren_ch25_sft")
    critic = load_critic()
    rng = random.Random(3)
    gs, rewards = [], []
    for _ in range(DRAWS):
        bun = bundle(model, sample_pairs(rng, FLUID_TR), reward_kind, 1.0, GROUP, critic)
        rewards.append(bun["r"].mean().item())
        adv = kind_fn(bun)
        loss = pg_loss(bun["tok_lp"], adv, bun["keep"])
        model.zero_grad(set_to_none=True)
        loss.backward()
        gs.append(flat_grads(model).cpu())
        model.zero_grad(set_to_none=True)
    G = torch.stack(gs)
    var = ((G - G.mean(0)) ** 2).sum(1).mean().item()
    log(f"try {label:18s}  E||g-mean||^2 {var:.4g}  mean R {sum(rewards)/len(rewards):.3f}  draws {DRAWS}")
    return {"var": var, "mean_reward": sum(rewards) / len(rewards), "draws": DRAWS, "label": label}


def f(log):
    out = {}
    out["loo"] = var_of(lambda b: leave_one_out(b["r"], GROUP), log, "leave-one-out")
    out["group"] = var_of(lambda b: advantages(b["r"], group=GROUP, kind="group"), log, "group")
    out["group-std"] = var_of(lambda b: advantages(b["r"], group=GROUP, kind="group", normalise=True), log, "group-std")
    out["none-shifted"] = var_of(lambda b: advantages(b["r"], kind="none"), log, "none-shifted")
    out["none-binary"] = var_of(lambda b: advantages(b["r"], kind="none"), log, "none-binary", reward_kind="binary")
    out["mean-binary"] = var_of(lambda b: advantages(b["r"], kind="mean"), log, "mean-binary", reward_kind="binary")
    # ratios against group and against none-shifted
    out["loo_vs_group"] = out["loo"]["var"] / out["group"]["var"]
    out["std_vs_group"] = out["group-std"]["var"] / out["group"]["var"]
    out["binary_none_vs_mean"] = out["none-binary"]["var"] / out["mean-binary"]["var"]
    out["shifted_none_vs_group"] = out["none-shifted"]["var"] / out["group"]["var"]
    log(f"try loo / group = {out['loo_vs_group']:.3f}")
    log(f"try group-std / group = {out['std_vs_group']:.3f}")
    log(f"try binary none / mean = {out['binary_none_vs_mean']:.3f}")
    log(f"try shifted none / group = {out['shifted_none_vs_group']:.3f}")
    return out

print("== try-its ==")
cached("try-its", f)
