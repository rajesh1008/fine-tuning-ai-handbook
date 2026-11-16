"""REINFORCE with no baseline, a batch-mean baseline, a group baseline, and GAE.

Gradient variance is measured on the frozen Chapter 14 clerk-SFT policy, using
the same rollouts for every estimator. Each method is then trained from that
checkpoint for RL_STEPS steps.
"""
import random, time
import torch
from common import *

KINDS = ("none", "mean", "group", "gae")
VAR_DRAWS, RL_STEPS, RL_LR, LOG_EVERY = 48, 80, 3e-5, 20
CRITIC_WARM = 30


def fit_critic(model, log, steps=CRITIC_WARM):
    critic = ValueHead(model.c.d)
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-3)
    rng = random.Random(1)
    last = 0.0
    for s in range(1, steps + 1):
        bun = bundle(model, sample_pairs(rng, FLUID_TR), "shifted", 1.0, GROUP, critic)
        v = bun["v"]
        ret = mc_returns(bun["r"], bun["keep"])
        loss = (((v[:, :-1] - ret) ** 2) * bun["keep"]).sum() / bun["keep"].sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
        last = loss.item()
    log(f"critic warm {steps}  value loss {last:.3f}  mean V {v[:, 0].mean().item():.3f}  mean R {bun['r'].mean().item():.3f}")
    torch.save({"cfg": {"d": model.c.d}, "state": critic.state_dict()}, CK / "wren_ch25_critic.pt")
    return critic


def load_critic():
    ck = torch.load(CK / "wren_ch25_critic.pt", map_location="cpu", weights_only=False)
    critic = ValueHead(ck["cfg"]["d"]); critic.load_state_dict(ck["state"])
    return critic


def variance(log):
    model = load("wren_ch25_sft")
    critic = fit_critic(model, log)
    rng = random.Random(2)
    grads = {k: [] for k in KINDS}
    rewards = []
    for i in range(VAR_DRAWS):
        bun = bundle(model, sample_pairs(rng, FLUID_TR), "shifted", 1.0, GROUP, critic)
        rewards.append(bun["r"].mean().item())
        for kind in KINDS:
            model.zero_grad(set_to_none=True)
            # [listing: variance-step]
            loss = loss_for(kind, bun)
            loss.backward(retain_graph=True)
            grads[kind].append(flat_grads(model).cpu())
            # [/listing]
        model.zero_grad(set_to_none=True)
    report = {"draws": VAR_DRAWS, "mean_reward": sum(rewards) / len(rewards)}
    for kind in KINDS:
        G = torch.stack(grads[kind])
        mean = G.mean(0)
        var = ((G - mean) ** 2).sum(1).mean().item()
        msq = (G ** 2).sum(1).mean().item()
        nrm = G.norm(dim=1)
        report[kind] = {"var": var, "mean_sq": msq, "mean_norm": nrm.mean().item(),
                        "std_norm": nrm.std(unbiased=False).item()}
        log(f"variance {kind:5s}  E||g-mean||^2 {var:.4g}  E||g||^2 {msq:.4g}  mean |g| {nrm.mean().item():.4g}")
    base = report["none"]["var"]
    for kind in KINDS:
        report[kind]["ratio"] = report[kind]["var"] / base if base else 0.0
        log(f"variance ratio {kind:5s} / none = {report[kind]['ratio']:.3f}")
    return report


def train_kind(kind, log, steps=RL_STEPS, lr=RL_LR, seed=0):
    model = load("wren_ch25_sft")
    critic = opt_c = None
    if kind == "gae":
        critic = load_critic()
        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    hist, t0 = [], time.time()
    for s in range(1, steps + 1):
        stats, _ = rl_step(model, opt, sample_pairs(rng, FLUID_TR), kind=kind,
                           critic=critic, critic_opt=opt_c)
        if s % LOG_EVERY == 0 or s == steps:
            acc = accuracy(model, FLUID_TE)
            hist.append((s, stats["reward"], stats["exact"], acc[0], acc[1], acc[2], stats["grad_norm"]))
            log(f"rl {kind:5s} step {s:4d}  reward {stats['reward']:.3f}  exact {stats['exact']:.3f}  "
                f"greedy all {acc[0]:.3f}  carry {acc[1]:.3f}  no-carry {acc[2]:.3f}  "
                f"grad {stats['grad_norm']:.3f}  ({time.time()-t0:.0f}s)")
        else:
            hist.append((s, stats["reward"], stats["exact"], None, None, None, stats["grad_norm"]))
    save(model, f"wren_ch25_rl_{kind}")
    final = accuracy(model, FLUID_TE)
    start = accuracy(load("wren_ch25_sft"), FLUID_TE)
    log(f"rl {kind:5s} final all {final[0]:.3f}  carry {final[1]:.3f}  (start all {start[0]:.3f}  carry {start[1]:.3f})")
    return {"hist": hist, "final": list(final), "start": list(start)}


print("== variance ==")
cached("variance", variance, "wren_ch25_critic")

for kind in KINDS:
    print(f"== learn-{kind} ==")
    cached(f"learn-{kind}", lambda log, k=kind: train_kind(k, log), f"wren_ch25_rl_{kind}")
