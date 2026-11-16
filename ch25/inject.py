"""Deliberate failure: a sign error in the advantage, and a missing stop-gradient on the baseline."""
import random, time
import torch
from common import *

STEPS, LR, LOG_EVERY = 60, 3e-5, 20


def run(log, flip_sign=False, detach_adv=True, kind="group", name="wren_ch25_inject_sign"):
    model = load("wren_ch25_sft")
    critic = opt_c = None
    if kind == "gae":
        ck = torch.load(CK / "wren_ch25_critic.pt", map_location="cpu", weights_only=False)
        critic = ValueHead(ck["cfg"]["d"]); critic.load_state_dict(ck["state"])
        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    rng = random.Random(0)
    hist, t0 = [], time.time()
    start = accuracy(model, FLUID_TE)
    log(f"inject flip={flip_sign} detach={detach_adv} kind={kind} start all {start[0]:.3f}  carry {start[1]:.3f}")
    for s in range(1, STEPS + 1):
        stats, bun = rl_step(model, opt, sample_pairs(rng, FLUID_TR), kind=kind,
                             critic=critic, critic_opt=opt_c, flip_sign=flip_sign, detach_adv=detach_adv)
        if kind == "gae":
            # record how large the raw (pre-detach) advantages were, and the critic's mean
            stats["mean_v"] = bun["v"][:, 0].mean().item() if "v" in bun else None
        if s % LOG_EVERY == 0 or s == STEPS:
            acc = accuracy(model, FLUID_TE)
            hist.append((s, stats["reward"], stats["exact"], acc[0], acc[1], stats["grad_norm"],
                         stats.get("mean_v")))
            log(f"inject flip={flip_sign} detach={detach_adv} step {s:4d}  reward {stats['reward']:.3f}  "
                f"exact {stats['exact']:.3f}  greedy {acc[0]:.3f}  carry {acc[1]:.3f}  "
                f"grad {stats['grad_norm']:.3f}  ({time.time()-t0:.0f}s)")
        else:
            hist.append((s, stats["reward"], stats["exact"], None, None, stats["grad_norm"], None))
    save(model, name)
    final = accuracy(model, FLUID_TE)
    log(f"inject flip={flip_sign} detach={detach_adv} final all {final[0]:.3f}  carry {final[1]:.3f}  "
        f"(start all {start[0]:.3f}  carry {start[1]:.3f}  delta all {final[0]-start[0]:+.3f})")
    return {"hist": hist, "final": list(final), "start": list(start),
            "flip_sign": flip_sign, "detach_adv": detach_adv, "kind": kind}


print("== inject-sign ==")
cached("inject-sign", lambda log: run(log, flip_sign=True, detach_adv=True, kind="group",
                                     name="wren_ch25_inject_sign"), "wren_ch25_inject_sign")
print("== inject-nostop ==")
cached("inject-nostop", lambda log: run(log, flip_sign=False, detach_adv=False, kind="gae",
                                       name="wren_ch25_inject_nostop"), "wren_ch25_inject_nostop")
