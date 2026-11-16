"""The confident-reward thought experiment: reward the policy for being sure, not for being right."""
import random, time
import torch
from common import *

STEPS, LR, LOG_EVERY = 80, 3e-5, 20


def confidence_reward(tok_lp, keep):
    """Length-normalised log-probability of the sampled completion, exponentiated into (0, 1]."""
    lp = (tok_lp * keep).sum(1) / keep.sum(1).clamp(min=1)
    return lp.exp()                     # 1.0 when the model is certain of what it just said


def train(log, use_task_reward=False, name="wren_ch25_confident", seed=0):
    model = load("wren_ch25_sft")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    rng = random.Random(seed)
    hist, t0 = [], time.time()
    start_ent = policy_entropy(model, FLUID_TE, n=16)
    start_acc = accuracy(model, FLUID_TE)
    log(f"confident start entropy {start_ent:.3f}  greedy all {start_acc[0]:.3f}  carry {start_acc[1]:.3f}")
    for s in range(1, STEPS + 1):
        pairs = sample_pairs(rng, FLUID_TR)
        bun = bundle(model, pairs, "shifted", 1.0, GROUP, critic=None)
        conf = confidence_reward(bun["tok_lp"].detach(), bun["keep"])
        if use_task_reward:
            r = 0.5 * bun["r"] / 10.0 + 0.5 * conf     # mix, in the spirit of using confidence plus a task
        else:
            r = conf
        adv = advantages(r, group=GROUP, kind="group")
        loss = pg_loss(bun["tok_lp"], adv, bun["keep"])
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        exact = exact_rate(bun["r"], "shifted")
        if s % LOG_EVERY == 0 or s == STEPS:
            acc = accuracy(model, FLUID_TE)
            ent = policy_entropy(model, FLUID_TE, n=16)
            hist.append((s, r.mean().item(), exact, acc[0], acc[1], ent, gn))
            log(f"confident{' +task' if use_task_reward else ''} step {s:4d}  conf {r.mean().item():.3f}  "
                f"exact {exact:.3f}  greedy {acc[0]:.3f}  carry {acc[1]:.3f}  "
                f"entropy {ent:.3f}  grad {gn:.3f}  ({time.time()-t0:.0f}s)")
        else:
            hist.append((s, r.mean().item(), exact, None, None, None, gn))
    save(model, name)
    acc = accuracy(model, FLUID_TE)
    ent = policy_entropy(model, FLUID_TE, n=16)
    bun = bundle(model, FLUID_TE[:4], "shifted", 1.0, group=1)
    for (a, b), c in zip(FLUID_TE[:4], bun["comps"]):
        log(f"sample {task.prompt(a, b)!r} -> {c!r}")
    log(f"confident{' +task' if use_task_reward else ''} final greedy {acc[0]:.3f}  carry {acc[1]:.3f}  "
        f"entropy {ent:.3f}  (start greedy {start_acc[0]:.3f}  entropy {start_ent:.3f})")
    return {"hist": hist, "final": list(acc), "start": list(start_acc),
            "entropy": ent, "start_entropy": start_ent, "mixed": use_task_reward}


print("== confident ==")
cached("confident", lambda log: train(log, use_task_reward=False, name="wren_ch25_confident"),
       "wren_ch25_confident")
print("== confident-mix ==")
cached("confident-mix", lambda log: train(log, use_task_reward=True, name="wren_ch25_confident_mix"),
       "wren_ch25_confident_mix")
