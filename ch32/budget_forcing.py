"""Test-time compute: accuracy against a token budget, with and without s1-style 'Wait' forcing."""
import random

import torch

from common import (
    CFG, CH31_SFT, COT_NAME, EOS, GROK_NAME, INJECT_NAME, LENPEN_NAME, LENREWARD_NAME, LIMO_NAME,
    MAX_NEW, RL_NAME, SEED, WAIT_MARK, cached, decode_reply, load_wren, prompt_ids,
)
from envs.dose_env import make_splits
from kiln.rl import cached_rollout
from traces import classify

BUDGETS = (16, 32, 64, 96, 128, 160)
KS = (1, 2, 4, 8)
CKPTS = {
    "ch31_sft": CH31_SFT,
    "cot": COT_NAME,
    "grok": GROK_NAME,
    "limo": LIMO_NAME,
    "inject": INJECT_NAME,
    "rl": RL_NAME,
    "lenpen": LENPEN_NAME,
    "lenreward": LENREWARD_NAME,
}


def ids_until_eos(row_ids):
    out = []
    for i in row_ids:
        i = int(i)
        if i == EOS:
            break
        out.append(i)
    return out


def rollout(model, pids, max_new, temperature=0.0, stop=True):
    _, new = cached_rollout(model, pids, max_new, temperature=temperature, eos=EOS, stop=stop)
    return new


def _spend(model, prefix, left, waits, wait):
    for _ in range(waits):
        if left <= 0:
            break
        if prefix[-1] != EOS:
            prefix = prefix + wait
            left = max(0, left - len(wait))
        if left <= 0:
            break
        more = rollout(model, torch.tensor([prefix], dtype=torch.long), left, 0.0, True)[0]
        extra = ids_until_eos(more)
        prefix, left = prefix + extra, left - len(extra)
    return prefix


# Generate, and if the model stops early, append ' Wait' and spend the remaining budget.
# [listing: budget-force]
def force_wait(model, pids, max_new, waits=2):
    new = rollout(model, pids, max_new, temperature=0.0, stop=True)
    wait = list(WAIT_MARK.encode("utf-8"))
    pieces = []
    for i in range(pids.size(0)):
        prefix = pids[i].tolist() + ids_until_eos(new[i])
        left = max_new - len(ids_until_eos(new[i]))
        prefix = _spend(model, prefix, left, waits, wait)
        pieces.append(prefix[pids.size(1):])
    width = max((len(p) for p in pieces), default=0)
    out = torch.full((len(pieces), max(width, 1)), EOS, dtype=torch.long)
    for i, p in enumerate(pieces):
        if p:
            out[i, :len(p)] = torch.tensor(p)
    return [decode_reply(row.tolist()) for row in out], out
# [/listing]


def score_rows(model, rows, max_new, force=False):
    if force:
        pids = prompt_ids([r["prompt"] for r in rows])
        replies, _ = force_wait(model, pids, max_new)
        stopped = 1.0  # forcing may still end on EOS after the last wait
    else:
        pids = prompt_ids([r["prompt"] for r in rows])
        new = rollout(model, pids, max_new, 0.0, True)
        replies = [decode_reply(row.tolist()) for row in new]
        stopped = float(sum(1 for row in new if EOS in row.tolist()) / max(len(rows), 1))
    clfs = [classify(r, y) for r, y in zip(rows, replies)]
    return {
        "pass1": sum(c["outcome"] for c in clfs) / max(len(clfs), 1),
        "process": sum(c["process"] for c in clfs) / max(len(clfs), 1),
        "len": sum(c["len"] for c in clfs) / max(len(clfs), 1),
        "has_work": sum(1 for c in clfs if c["has_work"]) / max(len(clfs), 1),
        "stopped": stopped,
        "replies": replies,
    }


def pass_at_k(n, c, k):
    if c <= 0:
        return 0.0
    if k > n:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def sample_passk(model, rows, n=8, max_new=MAX_NEW, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    bags_o = [[] for _ in rows]
    bags_p = [[] for _ in rows]
    prompts = [r["prompt"] for r in rows]
    pids = prompt_ids(prompts)
    for _ in range(n):
        new = rollout(model, pids, max_new, temperature=1.0, stop=True)
        replies = [decode_reply(row.tolist()) for row in new]
        for i, (row, y) in enumerate(zip(rows, replies)):
            clf = classify(row, y)
            bags_o[i].append(clf["outcome"])
            bags_p[i].append(clf["process"])
    out = {}
    for k in KS:
        out[f"pass@{k}"] = sum(pass_at_k(n, int(round(sum(b))), k) for b in bags_o) / len(bags_o)
        out[f"process@{k}"] = sum(pass_at_k(n, int(round(sum(b))), k) for b in bags_p) / len(bags_p)
    out["n_samples"] = n
    out["n_prompts"] = len(rows)
    return out


def main():
    def run(log):
        from pathlib import Path
        from common import CK
        _, test = make_splits(seed=31)
        packed = {}
        for label, name in CKPTS.items():
            if not (CK / f"{name}.pt").exists():
                log(f"budget skip {label}  missing {name}.pt")
                continue
            model = load_wren(name, cfg=__import__("common", fromlist=["CFG"]).CFG)
            curves = {}
            for b in BUDGETS:
                plain = score_rows(model, test, b, force=False)
                forced = score_rows(model, test, b, force=True)
                curves[str(b)] = {
                    "plain": {k: v for k, v in plain.items() if k != "replies"},
                    "forced": {k: v for k, v in forced.items() if k != "replies"},
                }
                log(f"budget {label}  B={b}  plain pass@1 {plain['pass1']:.3f}  "
                    f"proc {plain['process']:.3f}  len {plain['len']:.1f}B  "
                    f"forced pass@1 {forced['pass1']:.3f}  proc {forced['process']:.3f}  "
                    f"len {forced['len']:.1f}B")
            pk = sample_passk(model, test, n=8, max_new=MAX_NEW)
            log(f"passk {label}  " + "  ".join(f"{k} {v:.3f}" for k, v in pk.items() if str(k).startswith("pass") or str(k).startswith("process")))
            packed[label] = {"curves": curves, "passk": pk}
        return packed

    cached("budget", run)


if __name__ == "__main__":
    main()
