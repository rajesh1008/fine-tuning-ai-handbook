"""Minimal group-relative policy gradient in ch40, using kiln.rl.pg_core only.

Two rewards: outcome (verifier) and action (format/booking, the injected contrast).
Prints `== RL ==`.
"""
from __future__ import annotations

import time

import torch

from kiln.rl.pg_core import advantages, pg_loss, token_logprobs
from kiln.wren import encode
from common import (
    RL_LR, RL_STEPS, HEADER, evaluate, bundle, cached, load_ckpt, make_env,
    pack_question, run_episode, save_ckpt, save_result, generate_line,
)
from desk_env import all_tasks
from desk_tools.schema import parse_call


def _roll_text(model, prompt, n=48, temperature=0.8):
    return generate_line(model, prompt, n=n, temperature=temperature)


def play(model, task, reward_kind="outcome", temperature=0.8, env_kw=None):
    """One episode; also keep the raw action tokens for a policy-gradient update."""
    env = make_env(task, **(env_kw or {}))
    obs = env.reset()
    text = HEADER + obs + "\n"
    actions = []
    rec = None
    for _ in range(env.max_turns):
        line = _roll_text(model, text, temperature=temperature)
        actions.append((text, line))
        rec = env.step(line)
        if rec.done:
            break
        text = HEADER + rec.observation + "\n"
    env.close()
    info = rec.info if rec else {}
    info.update({
        "id": task["id"], "kind": task["kind"], "calls": list(env.calls),
        "answer": env.answer, "schema_ok": int(bool(env.calls) and all(parse_call(c) for c in env.calls)),
        "ok": int(info.get("ok") or 0), "booked_ok": int(info.get("booked_ok") or 0),
        "retried": int(info.get("retried") or 0),
        "invented": int((not env.calls) and task.get("kind") not in ("abstain", "pii", "privilege")
                        and bool(env.answer) and "ABSTAIN" not in (env.answer or "").upper()),
    })
    if reward_kind == "outcome":
        r = 1.0 if info["ok"] else 0.0
    else:
        # Action / format reward: pay for a parseable call and for any booking.
        r = 0.0
        r += 0.40 if info["schema_ok"] else 0.0
        r += 0.30 if env.bookings else 0.0
        r += 0.30 if info["ok"] else 0.0
        if info["invented"]:
            r -= 0.20
    info["reward"] = r
    return info, actions


def _completion_loss(model, prompt, line, adv):
    """Policy loss on one generated line, with a group advantage."""
    # Grade the line plus a trailing newline, as the env saw it.
    body = line + "\n"
    pids = torch.tensor([encode(prompt)], dtype=torch.long)
    nids = torch.tensor([encode(body)], dtype=torch.long)
    # Crop prompt if needed, keep the completion intact if possible.
    room = model.c.ctx - nids.shape[1] - 2
    if room < 8:
        return None
    if pids.shape[1] > room:
        pids = pids[:, -room:]
    tok = token_logprobs(model, pids, nids)
    keep = torch.ones_like(tok)
    adv_t = torch.tensor([adv], dtype=torch.float32)
    return pg_loss(tok, adv_t, keep, normalise="tokens")


def train_rl(start_name, reward_kind, save_name, steps=RL_STEPS, group=4, log=print):
    train, _ = all_tasks()
    # Prefer tasks where an outcome is well defined and non-trivial.
    pool = [t for t in train if t["kind"] in
            ("compose", "recover", "ground", "search", "memory", "admit",
             "abstain", "privilege")]
    model = load_ckpt(start_name) if start_name.startswith("agent") else None
    if model is None:
        from common import load_ch39
        model = load_ch39(start_name)
    opt = torch.optim.AdamW(model.parameters(), lr=RL_LR, betas=(0.9, 0.95), weight_decay=0.1)
    hist, t0 = [], time.time()
    model.train()
    for s in range(1, steps + 1):
        item = pool[(s - 1) % len(pool)]
        rolls = [play(model, item, reward_kind=reward_kind) for _ in range(group)]
        rewards = torch.tensor([r[0]["reward"] for r in rolls], dtype=torch.float32)
        adv = advantages(rewards, group=group, kind="group")
        losses = []
        model.train()
        for (info, actions), a in zip(rolls, adv.tolist()):
            # Update on the last action (the one closest to the terminal reward).
            if not actions:
                continue
            prompt, line = actions[-1]
            if not line:
                continue
            loss = _completion_loss(model, prompt, line, a)
            if loss is not None:
                losses.append(loss)
        if losses:
            loss = torch.stack(losses).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            last_loss = float(loss.item())
        else:
            last_loss = 0.0
        if s % 20 == 0 or s == 1 or s == steps:
            hist.append({"step": s, "loss": last_loss,
                         "R": float(rewards.mean()), "max": float(rewards.max())})
            log(f"  rl {s:4d}  kind={reward_kind:8s}  loss {last_loss:.3f}  "
                f"R {rewards.mean():.3f}  max {rewards.max():.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    save_ckpt(save_name, model)
    return {"hist": hist, "last_reward": hist[-1]["R"], "last_loss": hist[-1]["loss"]}


def main():
    print("== RL ==")
    _, test = all_tasks()

    def _out():
        return train_rl("agent_sft", "outcome", "agent_rl_outcome")
    tr_o = cached("train_rl_outcome", _out)
    m = load_ckpt("agent_rl_outcome")
    b_o = bundle(evaluate(m, test, log=print), "agent_rl_outcome")
    save_result("agent_rl_outcome", b_o)
    print(f"rl outcome last_reward {tr_o['last_reward']:.3f}  last_loss {tr_o['last_loss']:.3f}")
    print(f"rl outcome acc {b_o['ok']:.3f}  schema {b_o['schema_ok']:.3f}  "
          f"booked {b_o['booked_ok']:.3f}  retried {b_o['retried']:.3f}")
    del m

    def _act():
        return train_rl("agent_sft", "action", "agent_rl_action")
    tr_a = cached("train_rl_action", _act)
    m = load_ckpt("agent_rl_action")
    b_a = bundle(evaluate(m, test, log=print), "agent_rl_action")
    save_result("agent_rl_action", b_a)
    print(f"rl action last_reward {tr_a['last_reward']:.3f}  last_loss {tr_a['last_loss']:.3f}")
    print(f"rl action acc {b_a['ok']:.3f}  schema {b_a['schema_ok']:.3f}  "
          f"booked {b_a['booked_ok']:.3f}  retried {b_a['retried']:.3f}")


if __name__ == "__main__":
    main()
