"""KL-regularised REINFORCE, with and without the penalty, on exact and loose rewards."""
import random, time
import torch
from common import *

STEPS, LR, LOG_EVERY = 80, 3e-5, 20


def train(log, beta, reward_kind, max_new, name, stop=True, seed=0, lr=LR):
    model = load("wren_ch25_sft")
    ref = load("wren_ch25_sft"); ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    hist, t0 = [], time.time()
    for s in range(1, STEPS + 1):
        stats, bun = rl_step(model, opt, sample_pairs(rng, FLUID_TR), kind="group",
                             reward_kind=reward_kind, ref=ref, beta=beta,
                             stop=stop, max_new=max_new)
        ramble = ramble_len(bun["comps"])
        if s % LOG_EVERY == 0 or s == STEPS:
            acc = accuracy(model, FLUID_TE)
            k = mean_kl(model, ref, FLUID_TE, n=16)
            notes = notes_val(model)
            hist.append((s, stats["reward"], stats["exact"], acc[0], acc[1],
                         stats["kl"], k, stats["length"], notes, ramble))
            log(f"kl beta={beta} {reward_kind} step {s:4d}  reward {stats['reward']:.3f}  "
                f"exact {stats['exact']:.3f}  greedy {acc[0]:.3f}  carry {acc[1]:.3f}  "
                f"kl_step {stats['kl']:.4f}  kl_eval {k:.4f}  len {stats['length']:.2f}  "
                f"ramble {ramble:.2f}  notes {notes:.3f}  ({time.time()-t0:.0f}s)")
        else:
            hist.append((s, stats["reward"], stats["exact"], None, None,
                         stats["kl"], None, stats["length"], None, ramble))
    save(model, name)
    acc = accuracy(model, FLUID_TE)
    k = mean_kl(model, ref, FLUID_TE, n=16)
    notes = notes_val(model)
    start_notes = notes_val(load("wren_ch25_sft"))
    log(f"kl beta={beta} {reward_kind} final greedy {acc[0]:.3f}  carry {acc[1]:.3f}  "
        f"kl_eval {k:.4f}  notes {notes:.3f}  (start notes {start_notes:.3f})")
    bun = bundle(model, FLUID_TE[:4], reward_kind, temperature=1.0, group=1,
                 stop=stop, max_new=max_new)
    for (a, b), c in zip(FLUID_TE[:4], bun["comps"]):
        log(f"sample {task.prompt(a, b)!r} -> {c!r}  reward {reward_text(a, b, c, reward_kind)}")
    return {"hist": hist, "final": list(acc), "kl_eval": k, "notes": notes, "start_notes": start_notes,
            "beta": beta, "reward_kind": reward_kind, "length": hist[-1][7], "ramble": hist[-1][9]}


print("== kl-off ==")
cached("kl-off", lambda log: train(log, beta=0.0, reward_kind="shifted", max_new=6,
                                   name="wren_ch25_kl_off", stop=True),
       "wren_ch25_kl_off")
print("== kl-on ==")
cached("kl-on", lambda log: train(log, beta=0.05, reward_kind="shifted", max_new=6,
                                  name="wren_ch25_kl_on", stop=True),
       "wren_ch25_kl_on")
print("== kl-loose-off ==")
cached("kl-loose-off", lambda log: train(log, beta=0.0, reward_kind="loose", max_new=12,
                                         name="wren_ch25_kl_loose_off", stop=False),
       "wren_ch25_kl_loose_off")
print("== kl-loose-on ==")
cached("kl-loose-on", lambda log: train(log, beta=0.05, reward_kind="loose", max_new=12,
                                        name="wren_ch25_kl_loose_on", stop=False),
       "wren_ch25_kl_loose_on")

print("== kl-hot-off ==")
cached("kl-hot-off", lambda log: train(log, beta=0.0, reward_kind="shifted", max_new=6,
                                       name="wren_ch25_kl_hot_off", stop=True, lr=3e-4),
       "wren_ch25_kl_hot_off")
print("== kl-hot-on ==")
cached("kl-hot-on", lambda log: train(log, beta=0.05, reward_kind="shifted", max_new=6,
                                      name="wren_ch25_kl_hot_on", stop=True, lr=3e-4),
       "wren_ch25_kl_hot_on")
print("== kl-hot-loose-off ==")
cached("kl-hot-loose-off", lambda log: train(log, beta=0.0, reward_kind="loose", max_new=12,
                                             name="wren_ch25_kl_hot_loose_off", stop=False, lr=3e-4),
       "wren_ch25_kl_hot_loose_off")
print("== kl-hot-loose-on ==")
cached("kl-hot-loose-on", lambda log: train(log, beta=0.05, reward_kind="loose", max_new=12,
                                            name="wren_ch25_kl_hot_loose_on", stop=False, lr=3e-4),
       "wren_ch25_kl_hot_loose_on")
