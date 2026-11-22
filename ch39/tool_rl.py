"""A short group-relative policy-gradient run on tool calls (Search-R1 / ToolRL shape).

Reward is fine-grained: format, tool identity, arguments, and answer, plus a
recovery bonus. An outcome-only try-it lives in try_its.py.
Prints `== RL ==`.
"""
from __future__ import annotations

import copy
import time

import torch

from common import (
    RL_LR, RL_STEPS, all_items, bundle, cached, evaluate, load_ckpt,
    pack_question, save_ckpt, save_result,
)
from desk_tools.api import DeskAPI
from kiln.rl.pg_core import advantages, pg_loss, rollout, token_logprobs
from kiln.wren import decode, encode


# [listing: tool-reward]
def reward_of(item, score):
    """ToolRL-style sum of format, choice, argument and answer terms."""
    r = 0.0
    r += 0.25 if score["schema_ok"] else 0.0
    r += 0.25 if score["tool_ok"] else 0.0
    r += 0.20 if score["args_ok"] else 0.0
    r += 0.20 if score["ok"] else 0.0
    r += 0.10 if score["recovered"] else 0.0
    if score["invented"]:
        r -= 0.20
    return r
# [/listing]


def main():
    train, test = all_items()
    # Train only on a compact subset so 80 steps stay cheap on CPU.
    pool = [i for i in train if i["kind"] in ("stable", "update", "book", "recover", "abstain")]
    print("== RL ==")

    def _train():
        model = load_ckpt("tool_sft")
        ref = load_ckpt("tool_sft")
        for p in ref.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=RL_LR, betas=(0.9, 0.95), weight_decay=0.1)
        hist, t0 = [], time.time()
        group = 4
        model.train()
        for s in range(1, RL_STEPS + 1):
            item = pool[(s - 1) % len(pool)]
            prompt = pack_question(item["question"])
            pids = torch.tensor([encode(prompt)], dtype=torch.long)
            if pids.shape[1] > model.c.ctx - 8:
                pids = pids[:, -(model.c.ctx - 8):]
            rewards = []
            # Sample a group of first CALL lines; score them against the gold tool.
            new_list, lp_list = [], []
            for g in range(group):
                # Temperature 1.0 on a short CALL.
                _, new_ids = rollout(model, pids, max_new=40, temperature=1.0,
                                     eos=10, stop=True)
                tok_lp = token_logprobs(model, pids, new_ids)
                line = decode(new_ids[0].tolist()).split("\n")[0].strip()
                # Score as a one-shot call (no retry in the inner loop).
                api = DeskAPI(fail_oncall=0)
                from common import parse_call, score_episode, generate_line, format_result, ToolError
                calls, results, answer = [], [], ""
                if line.startswith("A:") or "ABSTAIN" in line.upper() and not line.startswith("CALL"):
                    answer = line[2:].strip() if line.startswith("A:") else line
                elif parse_call(line) or line.startswith("CALL"):
                    calls = [line if line.startswith("CALL") else "CALL " + line]
                    try:
                        result = api.execute(parse_call(calls[0]))
                        results = [str(result)]
                        answer = str(result)
                    except Exception as e:
                        kind = getattr(e, "kind", "err")
                        results = [f"ERROR {kind}"]
                        answer = ""
                else:
                    answer = line
                sc = score_episode(item, calls, answer or (results[0] if results else ""), results)
                # For tool-choice items, a correct CALL alone can earn the answer term
                # when the result string contains the target (code_lookup, taper, book).
                if not sc["ok"] and results and item["target"] != "ABSTAIN":
                    from common import hit
                    if hit(str(results[0]), item["target"]):
                        sc["ok"] = 1
                rewards.append(reward_of(item, sc))
                new_list.append(new_ids)
                lp_list.append(tok_lp)
            # Pad group to a batch.
            T = max(n.shape[1] for n in new_list)
            B = group
            padded = torch.zeros(B, T, dtype=torch.long)
            # pad with newline (10)
            padded.fill_(10)
            lps = torch.zeros(B, T)
            keep = torch.zeros(B, T)
            for i, (nids, lp) in enumerate(zip(new_list, lp_list)):
                t = nids.shape[1]
                padded[i, :t] = nids[0]
                lps[i, :t] = lp[0]
                keep[i, :t] = 1
            r = torch.tensor(rewards, dtype=torch.float32)
            adv = advantages(r, group=group, kind="group")
            # Recompute logprobs at current params (same as tok_lp if one step).
            pids_b = pids.repeat(B, 1)
            tok = token_logprobs(model, pids_b, padded)
            loss = pg_loss(tok, adv, keep)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if s % 20 == 0 or s == 1 or s == RL_STEPS:
                hist.append({"step": s, "loss": float(loss.item()),
                             "reward": float(r.mean()), "max": float(r.max())})
                print(f"  rl {s:4d}  loss {loss.item():.3f}  "
                      f"R {r.mean():.3f}  max {r.max():.3f}  ({time.time()-t0:.0f}s)")
        model.eval()
        save_ckpt("tool_rl", model)
        return {"hist": hist, "last_reward": hist[-1]["reward"] if hist else 0,
                "last_loss": hist[-1]["loss"] if hist else 0, "steps": RL_STEPS}

    tr = cached("train_tool_rl", _train)
    rl = load_ckpt("tool_rl")
    from common import all_items as _ai
    _, test = _ai()
    rows = evaluate(rl, test, log=print)
    b = bundle(rows, "tool_rl")
    save_result("tool_rl", b)
    print(f"tool_rl last_reward {tr['last_reward']:.3f}  last_loss {tr['last_loss']:.3f}")
    print(f"tool_rl acc {b['ok']:.3f}  schema {b['schema_ok']:.3f}  "
          f"tool {b['tool_ok']:.3f}  args {b['args_ok']:.3f}  "
          f"recover {b.get('recover_acc', 0):.3f}  "
          f"recovered {b['recovered']:.3f}  "
          f"abstain {b.get('abstain_acc', 0):.3f}")


if __name__ == "__main__":
    main()
