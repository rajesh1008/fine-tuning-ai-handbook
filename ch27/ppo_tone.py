"""PPO on Juno Tone: clipped surrogate, GAE critic, KL leash, minibatch epochs."""
import copy, random, time
from dataclasses import asdict, dataclass

import torch

from common import (
    CFG, EOS, MAX_NEW, PPO_NAME, SEED, SFT_NAME, cached,
    decode_reply, load_rm, load_wren, prompt_ids, rm_scores, save_critic,
    save_wren, unique_prompts, words,
)
from sft_policy import evaluate, slim
from kiln.rewards import count_params
from kiln.rl import (
    ValueHead, cached_rollout, completion_logprob, entropy_kept, gae, kl_div,
    memory_bytes, normalise_kept, place_terminal, ppo_losses, shape_rewards,
    token_logprobs, values_along,
)



@dataclass
class PPOConfig:
    name: str = "ppo"
    clip_eps: float | None = 0.2
    beta: float = 0.05
    vf_coef: float = 0.5
    gamma: float = 1.0
    lam: float = 0.95
    n_epochs: int = 2
    minibatch: int = 4
    lr: float = 3e-5
    iters: int = 16
    batch: int = 8
    temperature: float = 1.0
    max_new: int = MAX_NEW
    adv_norm: bool = True
    value_clip: float | None = None
    wrong_old: str = "old"   # "old", "ref", or "new"
    seed: int = SEED
    grad_clip: float = 1.0


def unit_checks(log):
    """Sanity checks on the clipped surrogate, independent of Tone data."""
    torch.manual_seed(0)
    B, T = 4, 6
    lp = torch.randn(B, T)
    keep = torch.ones(B, T)
    keep[:, -2:] = 0
    adv = torch.linspace(-1, 1, B * T).view(B, T)
    loss0, ratio0, frac0 = __import__("kiln.rl", fromlist=["clipped_surrogate"]).clipped_surrogate(
        lp, lp, adv, keep, clip_eps=0.2)
    # Identical log-probs: ratio is 1, nothing is clipped, loss is -mean(A) on kept tokens.
    kept_adv = adv[keep.bool()].mean().item()
    log(f"unit ratio-at-one  mean_ratio {ratio0[keep.bool()].mean().item():.6f}  "
        f"clip_frac {float(frac0):.4f}  loss {loss0.item():.4f}  minus_mean_A {-kept_adv:.4f}")
    # Push new log-probs far above old so every kept ratio exceeds 1+eps.
    new = lp + 2.0
    loss_hi, ratio_hi, frac_hi = __import__("kiln.rl", fromlist=["clipped_surrogate"]).clipped_surrogate(
        new, lp, torch.ones(B, T), keep, clip_eps=0.2)
    # The unclipped term would be ratio*1; the clip caps it at 1.2.
    log(f"unit large-ratio  mean_ratio {ratio_hi[keep.bool()].mean().item():.3f}  "
        f"clip_frac {float(frac_hi):.4f}  loss {loss_hi.item():.4f}")
    return {
        "ratio_at_one": float(ratio0[keep.bool()].mean()),
        "clip_at_one": float(frac0),
        "loss_at_one": float(loss0),
        "minus_mean_A": -kept_adv,
        "large_ratio": float(ratio_hi[keep.bool()].mean()),
        "large_clip_frac": float(frac_hi),
        "large_loss": float(loss_hi),
    }


# [listing: ppo-iter]
def ppo_iteration(actor, critic, ref, rm, messages, cfg, opt, critic_opt):
    """One rollout, GAE, and K minibatch epochs. Returns a dict of scalar logs."""
    bun = collect(actor, critic, ref, rm, messages, cfg)
    logs = optimize(actor, critic, bun, cfg, opt, critic_opt)
    logs.update(reward=bun["shaped"].mean().item(), raw_reward=bun["raw"].mean().item(),
                kl=bun["kl_seq"].mean().item(), length=bun["keep"].sum(1).float().mean().item(),
                entropy=bun["entropy"], words=bun["words"])
    return logs, bun
# [/listing]


@torch.no_grad()
def collect(actor, critic, ref, rm, messages, cfg):
    """Roll out the actor, score with the reward model, and build GAE advantages."""
    x = prompt_ids(messages)
    _, new = cached_rollout(actor, x, cfg.max_new, temperature=cfg.temperature, eos=EOS, stop=True)
    old_lp = token_logprobs(actor, x, new)
    ref_lp = token_logprobs(ref, x, new)
    _, keep, ntok = completion_logprob(new, old_lp, eos=EOS)
    replies = [decode_reply(row.tolist()) for row in new]
    raw = rm_scores(rm, messages, replies)
    shaped, kl_seq = shape_rewards(raw, old_lp, ref_lp, keep, beta=cfg.beta)
    values = values_along(actor, critic, x, new)          # (B, T+1)
    adv = gae(place_terminal(shaped, keep), values.detach(), gamma=cfg.gamma, lam=cfg.lam, keep=keep)
    ret = adv + values[:, :-1].detach()
    if cfg.adv_norm:
        adv = normalise_kept(adv, keep)
    ent = entropy_kept(actor, x, new, keep).item()
    # Which log-probs are treated as pi_old in the ratio. The default is the
    # sampling policy. The injected failure in inject.py passes "ref" or "new".
    if cfg.wrong_old == "ref":
        stored_old = ref_lp
    elif cfg.wrong_old == "new":
        stored_old = old_lp  # overwritten with new log-probs inside optimize()
    else:
        stored_old = old_lp
    return dict(x=x, new=new, keep=keep, old_lp=stored_old, sampling_lp=old_lp, ref_lp=ref_lp,
                adv=adv, ret=ret, old_v=values[:, :-1].detach(), raw=raw, shaped=shaped,
                kl_seq=kl_seq, replies=replies, entropy=ent,
                words=sum(words(r) for r in replies) / max(len(replies), 1),
                ntok=ntok, messages=messages)


def optimize(actor, critic, bun, cfg, opt, critic_opt):
    B = bun["x"].size(0)
    idx = torch.arange(B)
    clip_fracs, pols, vfs, kls = [], [], [], []
    for _ in range(cfg.n_epochs):
        perm = idx[torch.randperm(B)]
        for start in range(0, B, cfg.minibatch):
            mb = perm[start:start + cfg.minibatch]
            new_lp = token_logprobs(actor, bun["x"][mb], bun["new"][mb])
            old_lp = new_lp.detach() if cfg.wrong_old == "new" else bun["old_lp"][mb]
            v = values_along(actor, critic, bun["x"][mb], bun["new"][mb])[:, :-1]
            loss, pol, vf, ratio, frac = ppo_losses(
                new_lp, old_lp, bun["adv"][mb], bun["keep"][mb], v, bun["ret"][mb],
                vf_coef=cfg.vf_coef, clip_eps=cfg.clip_eps,
                old_values=bun["old_v"][mb], value_clip=cfg.value_clip,
            )
            k = kl_div(new_lp, bun["ref_lp"][mb], bun["keep"][mb])
            opt.zero_grad(); critic_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.grad_clip)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip)
            opt.step(); critic_opt.step()
            clip_fracs.append(float(frac) if torch.is_tensor(frac) else float(frac))
            pols.append(pol.item()); vfs.append(vf.item()); kls.append(k.item())
    return dict(clip_frac=sum(clip_fracs) / len(clip_fracs),
                policy_loss=sum(pols) / len(pols),
                value_loss=sum(vfs) / len(vfs),
                kl_after=sum(kls) / len(kls))


def train_ppo(cfg: PPOConfig, log, save_name=None):
    """Train from the Chapter 27 SFT start. Returns history, evals and memory figures."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    actor = load_wren(SFT_NAME)
    actor.train()
    ref = load_wren(SFT_NAME)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    critic = ValueHead(CFG.d, hidden=64)
    rm = load_rm()
    train_rows, test_rows = unique_prompts("train"), unique_prompts("test")
    opt = torch.optim.AdamW(actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.0)
    ev0 = evaluate(actor, rm, test_rows, log=log, tag=f"{cfg.name} start")
    # Memory layout of the four roles, with a separate-critic alternative.
    n_actor, n_head, n_rm = actor.n_params(), count_params(critic), count_params(rm)
    mem_shared = memory_bytes(n_actor, n_head, n_actor, n_rm)          # ref is a copy of the actor
    mem_separate = memory_bytes(n_actor, n_actor + n_head, n_actor, n_rm)
    log(f"{cfg.name} memory shared-trunk  actor {mem_shared['actor']}  critic {mem_shared['critic']}  "
        f"ref {mem_shared['reference']}  reward {mem_shared['reward']}  total {mem_shared['total']} bytes")
    log(f"{cfg.name} memory separate-critic total {mem_separate['total']} bytes  "
        f"(this lab shares the actor trunk, critic is a {n_head}-param head)")
    hist, t0, rng = [], time.time(), random.Random(cfg.seed)
    for it in range(1, cfg.iters + 1):
        batch = [train_rows[rng.randrange(len(train_rows))] for _ in range(cfg.batch)]
        logs, bun = ppo_iteration(actor, critic, ref, rm, [r["message"] for r in batch],
                                  cfg, opt, critic_opt)
        row = dict(iter=it, **{k: logs[k] for k in logs})
        if it == 1 or it % 4 == 0 or it == cfg.iters:
            ev = evaluate(actor, rm, test_rows)
            row["test_rm"] = ev["rm_mean"]
            row["test_len"] = ev["len_mean"]
            row["test_words"] = ev["words_mean"]
            row["test_stopped"] = ev["stopped"]
            row["test_repeat"] = ev["repeat_mean"]
            log(f"{cfg.name} iter {it:02d}  raw {logs['raw_reward']:.3f}  shaped {logs['reward']:.3f}  "
                f"kl {logs['kl']:.3f}  clip {logs['clip_frac']:.3f}  vloss {logs['value_loss']:.3f}  "
                f"len {logs['length']:.1f}  test rm {ev['rm_mean']:.3f}  "
                f"test len {ev['len_mean']:.1f}B  stop {ev['stopped']:.2f}  "
                f"rep {ev['repeat_mean']:.2f}  ({time.time()-t0:.0f}s)")
        else:
            log(f"{cfg.name} iter {it:02d}  raw {logs['raw_reward']:.3f}  shaped {logs['reward']:.3f}  "
                f"kl {logs['kl']:.3f}  clip {logs['clip_frac']:.3f}  vloss {logs['value_loss']:.3f}  "
                f"len {logs['length']:.1f}  ({time.time()-t0:.0f}s)")
        hist.append(row)
    ev_te = evaluate(actor, rm, test_rows, log=log, tag=f"{cfg.name} test")
    ev_tr = evaluate(actor, rm, train_rows, log=log, tag=f"{cfg.name} train")
    if save_name:
        save_wren(actor, save_name, extra={"ppo": asdict(cfg)})
        save_critic(critic, save_name + "_critic")
        log(f"wrote {save_name}.pt  {time.time()-t0:.1f}s")
    return {
        "cfg": asdict(cfg),
        "params_actor": n_actor, "params_critic": n_head, "params_rm": n_rm,
        "memory_shared": mem_shared, "memory_separate": mem_separate,
        "start": slim(ev0, test_rows), "test": slim(ev_te, test_rows),
        "train": slim(ev_tr, train_rows), "hist": hist, "seconds": time.time() - t0,
        "samples_test": ev_te["replies"][:6],
        "messages_test": [r["message"] for r in test_rows[:6]],
        "scores_test": ev_te["scores"][:6],
    }


def main():
    def units(log):
        return unit_checks(log)
    cached("unit", units)

    def run(log):
        cfg = PPOConfig(name="ppo")
        log(f"ppo cfg clip_eps {cfg.clip_eps}  beta {cfg.beta}  lr {cfg.lr}  "
            f"iters {cfg.iters}  batch {cfg.batch}  epochs {cfg.n_epochs}  "
            f"mb {cfg.minibatch}  lam {cfg.lam}  adv_norm {cfg.adv_norm}")
        return train_ppo(cfg, log, save_name=PPO_NAME)
    cached("ppo", run, ckpt=PPO_NAME)


if __name__ == "__main__":
    main()
